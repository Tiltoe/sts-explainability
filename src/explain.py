"""Explanations of STS scores and their automatic evaluation.

Three kinds of explanation:

* **Alignment** (bi-encoder): cosine matrix between contextual word
  embeddings, one-to-one alignment (greedy or Hungarian), then each word is
  *aligned* (agrees), *partial* (matched to a counterpart whose meaning
  differs) or *unaligned* (no counterpart). Done at word, chunk (spaCy noun
  chunks + remaining content words) and sentence level.
* **Attribution** (cross-encoder): Integrated Gradients (Captum) on the input
  embeddings, word occlusion (leave-one-out) and raw attention (CLS row of the
  last layer, and averaged over all layers) for comparison.
* **Evaluation**: ERASER-style comprehensiveness / sufficiency, deletion and
  insertion curves (faithfulness) and token-F1 / AUPRC against e-SNLI human
  highlights (plausibility).

Run ``python -m src.explain`` to produce every explanation table in ``results/``.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from models.advanced import BiEncoder, CrossEncoder
from models.utils import ROOT, load_config, save_json, set_seed
from src.evaluation import area_under_curve, auprc, token_f1, top_k_mask
from src.preprocessing import tokenize

RESULTS = ROOT / "results"
NEGATIONS = {"not", "no", "never", "n't", "nobody", "nothing", "none", "neither", "nor"}
STOP = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "for",
    "with",
    "and",
    "or",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "it",
    "its",
    "that",
    "this",
    "as",
    "from",
}

# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity between the rows of ``a`` and ``b``."""
    a = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-9, None)
    b = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-9, None)
    return a @ b.T


def greedy_align(sim: np.ndarray) -> list[tuple[int, int]]:
    """One-to-one greedy alignment: repeatedly take the most similar free pair.

    Args:
        sim: ``(n, m)`` similarity matrix.

    Returns:
        List of ``(i, j)`` pairs, ``min(n, m)`` of them.
    """
    if sim.size == 0:
        return []
    order = np.dstack(np.unravel_index(np.argsort(-sim, axis=None, kind="stable"), sim.shape))[0]
    used_i, used_j, pairs = set(), set(), []
    for i, j in order:
        if i in used_i or j in used_j:
            continue
        pairs.append((int(i), int(j)))
        used_i.add(i)
        used_j.add(j)
        if len(pairs) == min(sim.shape):
            break
    return sorted(pairs)


def hungarian_align(sim: np.ndarray) -> list[tuple[int, int]]:
    """Optimal one-to-one alignment maximising total similarity (Kuhn-Munkres)."""
    if sim.size == 0:
        return []
    rows, cols = linear_sum_assignment(-sim)
    return sorted(zip(rows.tolist(), cols.tolist()))


ALIGNERS: dict[str, Callable[[np.ndarray], list[tuple[int, int]]]] = {
    "greedy": greedy_align,
    "hungarian": hungarian_align,
}


def label_units(
    n: int, pairs: list[tuple[int, int]], sim: np.ndarray, side: int, hi: float, lo: float
) -> tuple[list[str], list[float], list[int]]:
    """Label each unit of one side from an alignment.

    Args:
        n: Number of units on this side.
        pairs: Alignment pairs ``(i, j)``.
        sim: Similarity matrix (rows = side 0).
        side: 0 for sentence 1, 1 for sentence 2.
        hi: Threshold for *aligned*.
        lo: Threshold for *partial* (below -> *unaligned*).

    Returns:
        ``(labels, similarity of the match, index of the match or -1)``; a
        word can be matched yet labelled *unaligned* when its match is too weak.
    """
    labels, sims, match = ["unaligned"] * n, [0.0] * n, [-1] * n
    for i, j in pairs:
        k, other = (i, j) if side == 0 else (j, i)
        s = float(sim[i, j])
        sims[k], match[k] = s, other
        labels[k] = "aligned" if s >= hi else ("partial" if s >= lo else "unaligned")
    return labels, sims, match


def word_embeddings(model: BiEncoder, words: Sequence[str]) -> np.ndarray:
    """Contextual embedding of each word (mean of its sub-word states).

    Args:
        model: A :class:`BiEncoder`.
        words: Pre-tokenised words of one sentence.

    Returns:
        ``(len(words), dim)`` array (zeros for words lost to truncation).
    """
    model.eval()
    enc = model.tokenizer(
        [list(words)], is_split_into_words=True, truncation=True, max_length=model.max_len, return_tensors="pt"
    )
    word_ids = enc.word_ids(0)
    with torch.no_grad():
        hidden = (
            model.backbone(
                input_ids=enc["input_ids"].to(model.device), attention_mask=enc["attention_mask"].to(model.device)
            )
            .last_hidden_state[0]
            .float()
            .cpu()
            .numpy()
        )
    out = np.zeros((len(words), hidden.shape[1]), dtype=np.float32)
    counts = np.zeros(len(words))
    for pos, w in enumerate(word_ids):
        if w is not None:
            out[w] += hidden[pos]
            counts[w] += 1
    return out / np.clip(counts[:, None], 1, None)


def chunk_spans(words: Sequence[str], nlp=None) -> list[tuple[int, int, str]]:  # noqa: ANN001
    """Phrase-level units: spaCy noun chunks plus every remaining content word.

    Args:
        words: Words of the sentence (spaCy is run on these exact tokens).
        nlp: spaCy pipeline.

    Returns:
        Sorted list of ``(start, end, text)`` word spans covering content words.
    """
    from spacy.tokens import Doc

    from src.preprocessing import get_nlp

    nlp = nlp or get_nlp()
    doc = Doc(nlp.vocab, words=list(words))
    for _, proc in nlp.pipeline:
        doc = proc(doc)
    spans, covered = [], set()
    for nc in doc.noun_chunks:
        spans.append((nc.start, nc.end, nc.text))
        covered.update(range(nc.start, nc.end))
    function_pos = ("DET", "ADP", "AUX", "CCONJ", "SCONJ", "PART", "PUNCT", "SPACE")
    for t in doc:
        if t.i in covered:
            continue
        if t.pos_ not in function_pos or t.lower_ in NEGATIONS:
            spans.append((t.i, t.i + 1, t.text))
    return sorted(set(spans))


@dataclass
class AlignmentExplanation:
    """Word / chunk / sentence alignment between two sentences."""

    words1: list[str]
    words2: list[str]
    sim: np.ndarray
    labels1: list[str]
    labels2: list[str]
    sims1: list[float]
    sims2: list[float]
    match1: list[int]
    match2: list[int]
    chunks1: list[tuple[int, int, str]] = field(default_factory=list)
    chunks2: list[tuple[int, int, str]] = field(default_factory=list)
    chunk_pairs: list[tuple[int, int, float, str]] = field(default_factory=list)
    sentence_cosine: float = 0.0
    score: float = 0.0

    def divergence(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-word divergence ``1 - max cosine to the other sentence``."""
        return 1 - self.sim.max(1), 1 - self.sim.max(0)

    def word_score(self) -> float:
        """BERTScore-like F1 of soft word matches (a word-level similarity)."""
        if self.sim.size == 0:
            return 0.0
        r, p = self.sim.max(1).mean(), self.sim.max(0).mean()
        return float(2 * r * p / max(r + p, 1e-9))

    def chunk_score(self) -> float:
        """Mean similarity of aligned chunk pairs, penalised by unmatched chunks."""
        n = max(len(self.chunks1), len(self.chunks2), 1)
        return float(sum(max(s, 0.0) for _, _, s, _ in self.chunk_pairs) / n)

    def to_dict(self) -> dict:
        """JSON-friendly representation."""
        return {
            "words1": self.words1,
            "words2": self.words2,
            "labels1": self.labels1,
            "labels2": self.labels2,
            "sims1": self.sims1,
            "sims2": self.sims2,
            "chunks1": self.chunks1,
            "chunks2": self.chunks2,
            "chunk_pairs": self.chunk_pairs,
            "sentence_cosine": self.sentence_cosine,
            "score": self.score,
        }


def align_pair(
    model: BiEncoder,
    s1: str | Sequence[str],
    s2: str | Sequence[str],
    method: str = "hungarian",
    hi: float = 0.7,
    lo: float = 0.45,
    chunks: bool = True,
    nlp=None,  # noqa: ANN001
) -> AlignmentExplanation:
    """Explain a bi-encoder score by aligning words and chunks.

    Args:
        model: Bi-encoder.
        s1: First sentence (string or list of words).
        s2: Second sentence.
        method: ``"greedy"`` or ``"hungarian"``.
        hi: Aligned threshold.
        lo: Partial threshold.
        chunks: Also compute chunk-level alignment (needs spaCy).
        nlp: Optional spaCy pipeline.

    Returns:
        An :class:`AlignmentExplanation`.
    """
    w1 = tokenize(s1) if isinstance(s1, str) else list(s1)
    w2 = tokenize(s2) if isinstance(s2, str) else list(s2)
    e1, e2 = word_embeddings(model, w1), word_embeddings(model, w2)
    sim = cosine_matrix(e1, e2)
    pairs = ALIGNERS[method](sim)
    l1, s1v, m1 = label_units(len(w1), pairs, sim, 0, hi, lo)
    l2, s2v, m2 = label_units(len(w2), pairs, sim, 1, hi, lo)
    score = float(model.predict([" ".join(w1)], [" ".join(w2)])[0])
    exp = AlignmentExplanation(w1, w2, sim, l1, l2, s1v, s2v, m1, m2, sentence_cosine=score / 5.0, score=score)
    if chunks and w1 and w2:
        c1, c2 = chunk_spans(w1, nlp), chunk_spans(w2, nlp)
        if c1 and c2:
            ce1 = np.stack([e1[a:b].mean(0) for a, b, _ in c1])
            ce2 = np.stack([e2[a:b].mean(0) for a, b, _ in c2])
            csim = cosine_matrix(ce1, ce2)
            cpairs = ALIGNERS[method](csim)
            exp.chunks1, exp.chunks2 = c1, c2
            exp.chunk_pairs = [
                (
                    i,
                    j,
                    float(csim[i, j]),
                    "aligned" if csim[i, j] >= hi else ("partial" if csim[i, j] >= lo else "unaligned"),
                )
                for i, j in cpairs
            ]
    return exp


# ---------------------------------------------------------------------------
# Cross-encoder attributions
# ---------------------------------------------------------------------------


def _pair_encoding(model: CrossEncoder, w1: Sequence[str], w2: Sequence[str]) -> tuple[dict, list]:
    """Tokenise a word-split pair; return encoding and (sentence, word) per position."""
    enc = model.tokenizer(
        [list(w1)], [list(w2)], is_split_into_words=True, truncation=True, max_length=model.max_len, return_tensors="pt"
    )
    mapping = list(zip(enc.sequence_ids(0), enc.word_ids(0)))
    return {k: v.to(model.device) for k, v in enc.items()}, mapping


def _to_words(values: np.ndarray, mapping: list, n1: int, n2: int, agg: str = "sum") -> tuple[np.ndarray, np.ndarray]:
    """Aggregate per-sub-word values into per-word values for both sentences."""
    out = [np.zeros(n1), np.zeros(n2)]
    cnt = [np.zeros(n1), np.zeros(n2)]
    for v, (seq, w) in zip(values, mapping):
        if seq is None or w is None:
            continue
        out[seq][w] += v
        cnt[seq][w] += 1
    if agg == "mean":
        out = [o / np.clip(c, 1, None) for o, c in zip(out, cnt)]
    return out[0], out[1]


def integrated_gradients(
    model: CrossEncoder,
    w1: Sequence[str],
    w2: Sequence[str],
    steps: int = 32,
    max_steps: int = 256,
    rel_tol: float = 0.05,
    score_target: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Integrated Gradients (Sundararajan et al., 2017) on input embeddings.

    The baseline replaces every non-special token embedding with the [PAD]
    embedding; [CLS]/[SEP] are identical in input and baseline, so their
    attribution is exactly zero. The target is the regression logit.
    Attributions are summed over the embedding dimension and over the
    sub-words of each word.

    ``steps`` is doubled (up to ``max_steps``) until the completeness error
    ``|sum(attr) - (f(x) - f(x'))|`` is below ``rel_tol * |f(x) - f(x')|``.

    Returns:
        ``(attr_words1, attr_words2, convergence_delta)`` (absolute delta, logit units).
    """
    from captum.attr import IntegratedGradients

    model.eval()
    enc, mapping = _pair_encoding(model, w1, w2)
    emb_layer = model.backbone.get_input_embeddings()
    ids = enc["input_ids"]
    special = torch.tensor([[s is None for s, _ in mapping]], device=ids.device)
    base_ids = torch.where(special, ids, torch.full_like(ids, model.tokenizer.pad_token_id))
    with torch.no_grad():
        x, b = emb_layer(ids), emb_layer(base_ids)
    tti = enc.get("token_type_ids")

    def f(e: torch.Tensor) -> torch.Tensor:
        n = e.shape[0]
        mask = enc["attention_mask"].expand(n, -1)
        t = tti.expand(n, -1) if tti is not None else None
        logits = model.logits_from_embeds(e, mask, t)[0]
        return 5 * torch.sigmoid(logits) if score_target else logits

    ig = IntegratedGradients(f)
    with torch.no_grad():
        gap = abs(float(f(x)[0] - f(b)[0]))
    n = steps
    while True:
        # Riemann approximation of the path integral: with too few steps the
        # attributions do not sum to f(x) - f(x') (seen with 32 steps on real pairs).
        attr, delta = ig.attribute(
            x, baselines=b, n_steps=n, internal_batch_size=min(n, 32), return_convergence_delta=True
        )
        if abs(delta.item()) <= rel_tol * max(gap, 1e-6) or n >= max_steps:
            break
        n *= 2
    tok = attr.sum(-1)[0].detach().float().cpu().numpy()
    a1, a2 = _to_words(tok, mapping, len(w1), len(w2), "sum")
    return a1, a2, float(delta.abs().item())


def symmetric_integrated_gradients(model, w1, w2, **kwargs):
    """Average score-scale IG attributions, remapping the reversed word positions."""
    a1, a2, d1 = integrated_gradients(model, w1, w2, score_target=True, **kwargs)
    b2, b1, d2 = integrated_gradients(model, w2, w1, score_target=True, **kwargs)
    return (a1 + b1) / 2, (a2 + b2) / 2, (d1 + d2) / 2


def attention_scores(
    model: CrossEncoder, w1: Sequence[str], w2: Sequence[str]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Raw attention from [CLS]: last layer and mean over layers (heads averaged)."""
    model.eval()
    enc, mapping = _pair_encoding(model, w1, w2)
    with torch.no_grad():
        _, att = model.forward_encoded(enc, output_attentions=True)
    stack = torch.stack([a[0].float().mean(0)[0] for a in att])  # (layers, seq)
    last = stack[-1].cpu().numpy()
    mean = stack.mean(0).cpu().numpy()
    return {
        "attention_last": _to_words(last, mapping, len(w1), len(w2), "sum"),
        "attention_mean": _to_words(mean, mapping, len(w1), len(w2), "sum"),
    }


def occlusion(
    predict: Callable[[list[str], list[str]], np.ndarray], w1: Sequence[str], w2: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, float]:
    """Leave-one-word-out: ``score(full) - score(without word)`` for every word.

    Works for any model exposed as ``predict(list_s1, list_s2)``.
    """
    full = float(predict([" ".join(w1)], [" ".join(w2)])[0])
    s1s, s2s = [], []
    for i in range(len(w1)):
        s1s.append(" ".join(w1[:i] + w1[i + 1 :]))
        s2s.append(" ".join(w2))
    for j in range(len(w2)):
        s1s.append(" ".join(w1))
        s2s.append(" ".join(w2[:j] + w2[j + 1 :]))
    pred = predict(s1s, s2s) if s1s else np.zeros(0)
    d = full - pred
    return d[: len(w1)], d[len(w1) :], full


# ---------------------------------------------------------------------------
# Faithfulness (ERASER-style) and plausibility
# ---------------------------------------------------------------------------


def _remove(w1: Sequence[str], w2: Sequence[str], keep: np.ndarray) -> tuple[str, str]:
    """Rebuild a pair keeping only the words with ``keep == 1`` (joint index)."""
    n1 = len(w1)
    a = [w for w, k in zip(w1, keep[:n1]) if k]
    b = [w for w, k in zip(w2, keep[n1:]) if k]
    return " ".join(a), " ".join(b)


def faithfulness(
    predict: Callable[[list[str], list[str]], np.ndarray],
    w1: Sequence[str],
    w2: Sequence[str],
    importance: np.ndarray,
    ks: Sequence[float],
    curve_points: int = 10,
) -> dict[str, float]:
    """Comprehensiveness, sufficiency and deletion/insertion AUCs for one pair.

    ``importance`` covers the concatenation of both sentences' words (its
    absolute value is used for ranking). Removing a word means deleting it
    from the sentence string. All quantities are absolute score changes on
    the 0-5 scale:

    * comprehensiveness_k = |f(x) - f(x minus top-k%)|  (higher = better)
    * sufficiency_k       = |f(x) - f(top-k% only)|     (lower  = better)
    * deletion AUC  of |f(x) - f(x minus top-q)| for q in [0, 1]  (higher = better)
    * insertion AUC of |f(x) - f(top-q only)|   for q in [0, 1]  (lower  = better)
    """
    n = len(importance)
    order = np.argsort(-np.abs(importance), kind="stable")
    full = float(predict([" ".join(w1)], [" ".join(w2)])[0])
    batch1, batch2, tags = [], [], []
    for k in ks:
        m = max(1, int(round(k * n)))
        top = np.zeros(n, int)
        top[order[:m]] = 1
        for tag, keep in (("comp", 1 - top), ("suff", top)):
            a, b = _remove(w1, w2, keep)
            batch1.append(a)
            batch2.append(b)
            tags.append((tag, k))
    qs = np.linspace(0, 1, curve_points + 1)
    for q in qs:
        m = int(round(q * n))
        top = np.zeros(n, int)
        top[order[:m]] = 1
        for tag, keep in (("del", 1 - top), ("ins", top)):
            a, b = _remove(w1, w2, keep)
            batch1.append(a)
            batch2.append(b)
            tags.append((tag, q))
    pred = predict(batch1, batch2)
    diffs = np.abs(full - pred)
    res: dict[str, list[float]] = {"comp": [], "suff": [], "del": [], "ins": []}
    for (tag, _), d in zip(tags, diffs):
        res[tag].append(float(d))
    return {
        "comprehensiveness": float(np.mean(res["comp"])),
        "sufficiency": float(np.mean(res["suff"])),
        "deletion_auc": area_under_curve(res["del"]),
        "insertion_auc": area_under_curve(res["ins"]),
    }


def plausibility(gold: np.ndarray, scores: np.ndarray, k: int) -> dict[str, float]:
    """Token-F1 (top-k) and AUPRC of word scores against a human rationale."""
    return {"token_f1": token_f1(gold, top_k_mask(scores, k)), "auprc": auprc(gold, scores)}


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------


def load_final_models(device: str, seed: int = 42) -> tuple[BiEncoder, CrossEncoder]:
    """Load the seed-``seed`` checkpoints of the final bi- and cross-encoder."""
    ck = ROOT / "checkpoints"
    bi = next(p for p in ck.glob(f"final__bi_mean_*_seed{seed}"))
    ce = next(p for p in ck.glob(f"final__cross_*_seed{seed}"))
    cross = CrossEncoder.load(ce)
    return BiEncoder.load(bi).to(device), cross.to(device)


def explanation_scores(
    bi: BiEncoder, ce: CrossEncoder, w1: list[str], w2: list[str], steps: int, method: str = "hungarian"
) -> dict[str, np.ndarray]:
    """All word-importance vectors (joint over both sentences) for one pair."""
    out: dict[str, np.ndarray] = {}
    exp = align_pair(bi, w1, w2, method=method, chunks=False)
    d1, d2 = exp.divergence()
    out["bi_align_divergence"] = np.concatenate([d1, d2])
    out["bi_align_agreement"] = 1 - out["bi_align_divergence"]
    o1, o2, _ = occlusion(lambda a, b: bi.predict(a, b), w1, w2)
    out["bi_occlusion"] = np.concatenate([o1, o2])
    a1, a2, _ = integrated_gradients(ce, w1, w2, steps)
    out["ce_ig"] = np.concatenate([a1, a2])
    for name, (x1, x2) in attention_scores(ce, w1, w2).items():
        out[f"ce_{name}"] = np.concatenate([x1, x2])
    o1, o2, _ = occlusion(lambda a, b: ce.predict(a, b), w1, w2)
    out["ce_occlusion"] = np.concatenate([o1, o2])
    return out


def run_faithfulness(bi: BiEncoder, ce: CrossEncoder, n: int, seed: int) -> pd.DataFrame:
    """Faithfulness of every method on ``n`` random STS-B dev pairs."""
    cfg = load_config()
    dev = pd.read_csv(ROOT / "data/processed/stsb_dev.csv").sample(n, random_state=seed)
    rng = np.random.default_rng(seed)
    rows = []
    for _, r in dev.iterrows():
        w1, w2 = tokenize(r["s1"]), tokenize(r["s2"])
        if not w1 or not w2:
            continue
        scores = explanation_scores(bi, ce, w1, w2, cfg["explain"]["ig_steps"])
        scores["random"] = rng.random(len(w1) + len(w2))
        for method, imp in scores.items():
            target = ce if method.startswith("ce_") else bi
            for model_name, mdl in (("bi", bi), ("ce", ce)):
                if method != "random" and mdl is not target:
                    continue
                f = faithfulness(lambda a, b, m=mdl: m.predict(a, b), w1, w2, imp, cfg["explain"]["eraser_k"])
                rows.append({"id": r["id"], "method": method, "model": model_name, **f})
    return pd.DataFrame(rows)


def run_plausibility(bi: BiEncoder, ce: CrossEncoder, seed: int) -> pd.DataFrame:
    """Plausibility of every method against e-SNLI human highlights."""
    cfg = load_config()
    es = pd.read_csv(ROOT / "data/processed/esnli.csv", keep_default_na=False)
    gold_all = [
        np.array([int(v) >= 1 for v in (r["votes1"] + " " + r["votes2"]).split()], int) for _, r in es.iterrows()
    ]
    ratio = float(np.mean([g.mean() for g in gold_all]))
    rng = np.random.default_rng(seed)
    rows = []
    for (_, r), gold in zip(es.iterrows(), gold_all):
        w1, w2 = r["tokens1"].split(), r["tokens2"].split()
        scores = explanation_scores(bi, ce, w1, w2, cfg["explain"]["ig_steps"])
        exp_g = align_pair(bi, w1, w2, method="greedy", chunks=False)
        scores["bi_align_divergence_greedy"] = np.concatenate(_alignment_divergence(exp_g))
        exp_h = align_pair(bi, w1, w2, method="hungarian", chunks=False)
        scores["bi_align_divergence_hungarian"] = np.concatenate(_alignment_divergence(exp_h))
        scores["random"] = rng.random(len(gold))
        k = max(1, int(round(ratio * len(gold))))
        for method, s in scores.items():
            for variant, vals in (("signed", s), ("abs", np.abs(s))):
                if variant == "abs" and np.all(s >= 0):
                    continue
                rows.append(
                    {
                        "id": r["id"],
                        "label": r["label"],
                        "method": method,
                        "variant": variant,
                        **plausibility(gold, vals, k),
                    }
                )
    df = pd.DataFrame(rows)
    df.attrs["rationale_ratio"] = ratio
    return df


def _alignment_divergence(exp: AlignmentExplanation) -> tuple[np.ndarray, np.ndarray]:
    """Compute divergence from the one-to-one alignment.

    It is 1 - sim of the assigned match (1 for unmatched words). Unlike :meth:`divergence` it differs between the
    greedy and Hungarian aligners.
    """
    d1 = np.array([1 - s if m >= 0 else 1.0 for s, m in zip(exp.sims1, exp.match1)])
    d2 = np.array([1 - s if m >= 0 else 1.0 for s, m in zip(exp.sims2, exp.match2)])
    return d1, d2


def run_levels(bi: BiEncoder, n: int, seed: int) -> pd.DataFrame:
    """Word / chunk / sentence-level similarities and alignment stats on dev pairs."""
    dev = pd.read_csv(ROOT / "data/processed/stsb_dev.csv").sample(n, random_state=seed)
    rows = []
    for _, r in dev.iterrows():
        rec = {"id": r["id"], "score": r["score"], "genre": r["genre"]}
        for method in ("greedy", "hungarian"):
            exp = align_pair(bi, r["s1"], r["s2"], method=method)
            labels = exp.labels1 + exp.labels2
            rec[f"{method}_word_score"] = exp.word_score()
            rec[f"{method}_chunk_score"] = exp.chunk_score()
            rec[f"{method}_assign_word"] = float(np.mean(exp.sims1 + exp.sims2)) if labels else 0.0
            for lab in ("aligned", "partial", "unaligned"):
                rec[f"{method}_frac_{lab}"] = labels.count(lab) / max(len(labels), 1)
            rec["sentence_score"] = exp.score
        rows.append(rec)
    return pd.DataFrame(rows)


EXAMPLES = {
    "paraphrase": ("A man is playing a guitar on stage.", "Someone performs on stage with a guitar."),
    "negation": ("The children are playing in the park.", "The children are not playing in the park."),
    "numbers": ("Three people were injured in the accident.", "Thirty people were injured in the accident."),
    "paws": ("The dog chased the cat across the garden.", "The cat chased the dog across the garden."),
}


def example_explanations(bi: BiEncoder, ce: CrossEncoder) -> dict:
    """Full explanations (alignment + IG + attention) of the demo examples, as JSON."""
    out = {}
    for name, (s1, s2) in EXAMPLES.items():
        exp = align_pair(bi, s1, s2)
        a1, a2, delta = integrated_gradients(ce, exp.words1, exp.words2)
        att = attention_scores(ce, exp.words1, exp.words2)["attention_last"]
        out[name] = {
            **exp.to_dict(),
            "sim": exp.sim.tolist(),
            "cross_score": float(ce.predict([s1], [s2])[0]),
            "ig1": a1.tolist(),
            "ig2": a2.tolist(),
            "ig_delta": delta,
            "att1": att[0].tolist(),
            "att2": att[1].tolist(),
        }
    return out


def main() -> None:
    """Run faithfulness, plausibility and level-comparison experiments."""
    from models.utils import get_device

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-faith", type=int, default=300)
    ap.add_argument("--n-levels", type=int, default=500)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device(args.device)
    bi, ce = load_final_models(device)
    t0 = time.time()
    save_json(example_explanations(bi, ce), RESULTS / "explain_examples.json")
    lv = run_levels(bi, args.n_levels, cfg["seed"])
    lv.to_csv(RESULTS / "explain_levels_dev.csv", index=False)
    print(f"levels: {time.time() - t0:.0f}s")
    pl = run_plausibility(bi, ce, cfg["seed"])
    pl.to_csv(RESULTS / "explain_plausibility_esnli.csv", index=False)
    save_json({"rationale_ratio": pl.attrs["rationale_ratio"]}, RESULTS / "esnli_rationale_ratio.json")
    print(f"plausibility: {time.time() - t0:.0f}s")
    fa = run_faithfulness(bi, ce, args.n_faith, cfg["seed"])
    fa.to_csv(RESULTS / "explain_faithfulness_dev.csv", index=False)
    print(f"faithfulness: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
