"""Text normalisation, dataset loading and the processed-data builder.

Run ``python -m src.preprocessing`` to turn ``data/raw`` into ``data/processed``.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from models.utils import ROOT, load_config

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

GENRE_MAP = {"main-news": "news", "main-captions": "captions", "main-forums": "forums", "main-forum": "forums"}
SPLIT_MAP = {"train": "train", "validation": "dev", "dev": "dev", "test": "test"}
_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)*|\w+(?:'\w+)?|[^\w\s]", re.UNICODE)
_NUM_RE = re.compile(r"^\d+(?:[.,]\d+)*$")
NUMBER_WORDS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "twenty",
    "thirty",
    "hundred",
    "thousand",
    "million",
    "billion",
    "dozen",
    "half",
}


def normalize_text(text: str) -> str:
    """Normalise a raw sentence.

    Applies NFKC Unicode normalisation, replaces curly quotes, collapses
    whitespace and strips the ends. Case is preserved (transformers are cased
    or handle case themselves).

    Args:
        text: Raw sentence (non-strings are converted, ``None``/NaN -> "").

    Returns:
        The cleaned sentence.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Light regex tokeniser (words, numbers with separators, punctuation).

    Args:
        text: Input sentence.

    Returns:
        List of surface tokens.
    """
    return _TOKEN_RE.findall(normalize_text(text))


def is_number(token: str) -> bool:
    """Return True if ``token`` is a digit string or an English number word."""
    return bool(_NUM_RE.match(token)) or token.lower() in NUMBER_WORDS


@lru_cache(maxsize=1)
def get_nlp():  # noqa: ANN201 - spaCy Language object
    """Load (once) the small English spaCy pipeline used for lemmas/POS/chunks."""
    import spacy

    return spacy.load("en_core_web_sm")


def lemmas(text: str, drop_punct: bool = True, nlp=None) -> list[str]:  # noqa: ANN001
    """Lower-cased lemmas of a sentence using spaCy.

    Args:
        text: Input sentence.
        drop_punct: Whether to remove punctuation tokens.
        nlp: Optional spaCy pipeline (defaults to :func:`get_nlp`).

    Returns:
        List of lemmas.
    """
    nlp = nlp or get_nlp()
    doc = nlp(normalize_text(text))
    return [t.lemma_.lower() for t in doc if not (drop_punct and (t.is_punct or t.is_space))]


# ---------------------------------------------------------------------------
# Dataset loaders (from data/raw)
# ---------------------------------------------------------------------------


def load_stsb_raw(split: str, raw_dir: Path = RAW) -> pd.DataFrame:
    """Load one official STS-B split into the unified schema.

    Args:
        split: ``train``, ``dev`` or ``test``.
        raw_dir: Directory with the raw CSVs.

    Returns:
        DataFrame with columns ``id, s1, s2, score, genre, source, year, split``.
    """
    hf_split = {"train": "train", "dev": "validation", "test": "test"}[split]
    df = pd.read_csv(raw_dir / f"stsb_{hf_split}.csv", keep_default_na=False)
    out = pd.DataFrame(
        {
            "id": [f"stsb-{split}-{i}" for i in range(len(df))],
            "s1": df["sentence1"].map(normalize_text),
            "s2": df["sentence2"].map(normalize_text),
            "score": df["score"].astype(float),
            "genre": df["genre"].map(GENRE_MAP).fillna(df["genre"]),
            "source": df["dataset"],
            "year": df["year"].astype(str),
            "split": split,
        }
    )
    return out


def load_sick_raw(raw_dir: Path = RAW) -> pd.DataFrame:
    """Load SICK-R (relatedness, 1-5 scale) mapped linearly to 0-5.

    The mapping ``(x - 1) * 5 / 4`` is monotone, so it leaves Pearson and
    Spearman unchanged and only matters for MSE.
    """
    df = pd.read_csv(raw_dir / "sickr_test.csv", keep_default_na=False)
    return pd.DataFrame(
        {
            "id": [f"sick-{i}" for i in range(len(df))],
            "s1": df["sentence1"].map(normalize_text),
            "s2": df["sentence2"].map(normalize_text),
            "score": (df["score"].astype(float) - 1.0) * 5.0 / 4.0,
            "genre": "sick",
            "split": "ood",
        }
    )


def load_paws_raw(n: int | None, seed: int, raw_dir: Path = RAW) -> pd.DataFrame:
    """Load a label-balanced subsample of PAWS-Wiki ``labeled_final`` test.

    PAWS has binary labels (1 = paraphrase). ``score`` is set to ``5 * label``
    for convenience; the main PAWS metric is ROC-AUC of the predicted score.
    """
    df = pd.read_csv(raw_dir / "paws_test.csv", keep_default_na=False)
    if n is not None and n < len(df):
        parts = [df[df["label"] == lab].sample(n // 2, random_state=seed) for lab in (0, 1)]
        df = pd.concat(parts).sort_values("id")
    return pd.DataFrame(
        {
            "id": [f"paws-{i}" for i in df["id"]],
            "s1": df["sentence1"].map(normalize_text),
            "s2": df["sentence2"].map(normalize_text),
            "label": df["label"].astype(int),
            "score": df["label"].astype(float) * 5.0,
            "genre": "paws",
            "split": "ood",
        }
    ).reset_index(drop=True)


def parse_esnli_marked(marked: str) -> tuple[list[str], list[int]]:
    """Parse an e-SNLI ``SentenceX_marked_k`` string.

    Highlighted words are wrapped in asterisks (``*word*``); the function
    returns the clean whitespace tokens and a 0/1 rationale mask.

    Args:
        marked: Sentence with ``*``-marked words.

    Returns:
        ``(tokens, mask)`` of equal length.
    """
    tokens: list[str] = []
    mask: list[int] = []
    for raw in str(marked).split():
        hl = raw.startswith("*") or raw.endswith("*")
        clean = raw.strip("*")
        if not clean:
            continue
        tokens.append(clean)
        mask.append(int(hl))
    return tokens, mask


def load_esnli_raw(n: int | None, seed: int, raw_dir: Path = RAW) -> pd.DataFrame:
    """Load e-SNLI test pairs with token-level human rationales.

    The rationale of a token is the number of annotators (0-3) who highlighted
    it; ``mask`` is the union (>= 1 annotator), the ERASER convention for
    e-SNLI. Pairs where the three annotators tokenised differently are dropped.
    """
    df = pd.read_csv(raw_dir / "esnli_test.csv", keep_default_na=False)
    df = df[df["gold_label"].isin(["entailment", "neutral", "contradiction"])]
    rows = []
    for _, r in df.iterrows():
        rec = {"id": f"esnli-{r['pairID']}", "label": r["gold_label"]}
        ok = True
        for side, col in (("1", "Sentence1_marked"), ("2", "Sentence2_marked")):
            toks0, votes = None, None
            for k in (1, 2, 3):
                toks, m = parse_esnli_marked(r[f"{col}_{k}"])
                if toks0 is None:
                    toks0, votes = toks, np.array(m)
                elif toks != toks0:
                    ok = False
                    break
                else:
                    votes = votes + np.array(m)
            if not ok:
                break
            rec[f"tokens{side}"] = " ".join(toks0)
            rec[f"votes{side}"] = " ".join(map(str, votes.tolist()))
        if ok:
            rec["s1"] = rec["tokens1"]
            rec["s2"] = rec["tokens2"]
            rows.append(rec)
    out = pd.DataFrame(rows)
    if n is not None and n < len(out):
        out = out.sample(n, random_state=seed).reset_index(drop=True)
    return out


def subsample_train(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Score-stratified subsample of the training set (data-size ablation).

    Args:
        df: Training frame with a ``score`` column.
        fraction: Fraction in (0, 1].
        seed: Random seed.

    Returns:
        The subsample (whole frame when ``fraction >= 1``).
    """
    if fraction >= 1.0:
        return df.reset_index(drop=True)
    bins = pd.cut(df["score"], bins=[-0.01, 1, 2, 3, 4, 5.01], labels=False)
    parts = [df[bins == b].sample(frac=fraction, random_state=seed) for b in sorted(bins.unique())]
    return pd.concat(parts).reset_index(drop=True)


def score_bin(score: float) -> str:
    """Bucket a gold STS score into the five ranges used in the analysis."""
    edges = [(1, "[0,1)"), (2, "[1,2)"), (3, "[2,3)"), (4, "[3,4)")]
    for hi, name in edges:
        if score < hi:
            return name
    return "[4,5]"


def load_processed(name: str) -> pd.DataFrame:
    """Read one processed CSV.

    Names: ``stsb_train``, ``stsb_dev``, ``stsb_test``, ``sick``, ``paws``, ``esnli``.
    """
    return pd.read_csv(PROCESSED / f"{name}.csv", keep_default_na=False)


def build_processed() -> None:
    """Create every file in ``data/processed`` from ``data/raw``."""
    cfg = load_config()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        df = load_stsb_raw(split)
        df.to_csv(PROCESSED / f"stsb_{split}.csv", index=False)
        print(f"stsb_{split}: {len(df)}")
    sick = load_sick_raw()
    if cfg["data"]["sick_eval_size"]:
        sick = sick.sample(cfg["data"]["sick_eval_size"], random_state=cfg["seed"])
    sick.to_csv(PROCESSED / "sick.csv", index=False)
    print(f"sick: {len(sick)}")
    paws = load_paws_raw(cfg["data"]["paws_eval_size"], cfg["seed"])
    paws.to_csv(PROCESSED / "paws.csv", index=False)
    print(f"paws: {len(paws)}")
    esnli = load_esnli_raw(cfg["data"]["esnli_eval_size"], cfg["seed"])
    esnli.to_csv(PROCESSED / "esnli.csv", index=False)
    print(f"esnli: {len(esnli)}")


if __name__ == "__main__":
    build_processed()
