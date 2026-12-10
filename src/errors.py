"""Error analysis of the best model: extraction, rule-based pre-annotation, statistics.

``python -m src.errors`` writes

* ``results/error_annotations.csv`` - every error with automatic categories and an
  empty ``validated_by_human`` column for manual review;
* ``results/tables/error_stats.csv`` and ``report/tables/errors.tex``.

The pre-annotation is a set of transparent heuristics; it is a starting point
for human validation, **not** a ground truth.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from models.baseline import jaccard
from models.utils import ROOT, save_json
from src.analysis import SYSTEMS, runs_for, to_tex
from src.explain import NEGATIONS
from src.preprocessing import get_nlp, is_number

RES = ROOT / "results"
CATEGORIES = [
    "negation",
    "numbers",
    "named_entities",
    "antonyms",
    "role_inversion",
    "short_sentence",
    "distant_paraphrase",
    "annotation_noise",
    "other",
]
LABELS = {
    "negation": "Negation",
    "numbers": "Numbers / quantities",
    "named_entities": "Named entities",
    "antonyms": "Antonyms",
    "role_inversion": "Role inversion",
    "short_sentence": "Short sentence",
    "distant_paraphrase": "Distant paraphrase",
    "annotation_noise": "Annotation noise (suspected)",
    "other": "Other",
}


@lru_cache(maxsize=1)
def _wordnet():  # noqa: ANN202
    """WordNet reader (downloaded on first use)."""
    import nltk

    try:
        from nltk.corpus import wordnet as wn

        wn.synsets("dog")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        from nltk.corpus import wordnet as wn
    return wn


def antonym_pairs(lem1: set[str], lem2: set[str]) -> list[tuple[str, str]]:
    """Lemma pairs (a in s1, b in s2) that WordNet lists as antonyms."""
    wn = _wordnet()
    out = []
    for a in lem1 - lem2:
        ants = {ant.name().lower() for s in wn.synsets(a) for lem in s.lemmas() for ant in lem.antonyms()}
        out += [(a, b) for b in (lem2 - lem1) if b in ants]
    return out


def annotate(row: pd.Series, others: dict[str, float]) -> tuple[list[str], str]:
    """Rule-based categories for one error.

    Args:
        row: Error row with ``s1, s2, score, pred, source``.
        others: Predictions of the other systems for the same pair (for noise detection).

    Returns:
        ``(categories, explanation note)``.
    """
    nlp = get_nlp()
    d1, d2 = nlp(row["s1"]), nlp(row["s2"])
    t1 = [t.lower_ for t in d1 if not t.is_punct]
    t2 = [t.lower_ for t in d2 if not t.is_punct]
    l1 = {t.lemma_.lower() for t in d1 if not (t.is_punct or t.is_stop)}
    l2 = {t.lemma_.lower() for t in d2 if not (t.is_punct or t.is_stop)}
    cats, notes = [], []
    neg1, neg2 = sum(t in NEGATIONS for t in t1), sum(t in NEGATIONS for t in t2)
    if neg1 != neg2:
        cats.append("negation")
        notes.append(f"negations {neg1} vs {neg2}")
    n1 = {t for t in t1 if is_number(t)}
    n2 = {t for t in t2 if is_number(t)}
    if (n1 or n2) and n1 != n2:
        cats.append("numbers")
        notes.append(f"numbers {sorted(n1)} vs {sorted(n2)}")
    e1 = {e.text.lower() for e in d1.ents if e.label_ not in ("CARDINAL", "QUANTITY", "ORDINAL", "PERCENT", "MONEY")}
    e2 = {e.text.lower() for e in d2.ents if e.label_ not in ("CARDINAL", "QUANTITY", "ORDINAL", "PERCENT", "MONEY")}
    if (e1 or e2) and e1 != e2:
        cats.append("named_entities")
        notes.append(f"entities {sorted(e1 ^ e2)[:4]}")
    ants = antonym_pairs(l1, l2)
    if ants:
        cats.append("antonyms")
        notes.append(f"antonyms {ants[:2]}")
    bag = jaccard(t1, t2)
    if row.get("source") == "paws" or (bag >= 0.9 and t1 != t2 and row["score"] < row["pred"]):
        cats.append("role_inversion")
        notes.append(f"bag-of-words Jaccard {bag:.2f}")
    if min(len(t1), len(t2)) <= 5:
        cats.append("short_sentence")
    over = row["pred"] > row["score"]
    if not over and row["score"] >= 3.0 and jaccard(l1, l2) < 0.35:
        cats.append("distant_paraphrase")
        notes.append(f"content-lemma Jaccard {jaccard(l1, l2):.2f}")
    # Suspected annotation noise: every other system errs in the same direction by > 1.
    if others and all(
        (p - row["score"]) * (row["pred"] - row["score"]) > 0 and abs(p - row["score"]) > 1.0 for p in others.values()
    ):
        cats.append("annotation_noise")
        notes.append("all systems disagree with gold in the same direction")
    return (cats or ["other"]), "; ".join(notes)


def collect_errors(threshold: float = 1.0, seed: int = 42) -> pd.DataFrame:
    """Errors of the best model (cross-encoder, deployed seed) on STS-B test and PAWS."""
    best = SYSTEMS["DeBERTa-v3-small (cross)"]
    test = pd.read_csv([f for f in runs_for(best, "test") if f"seed{seed}" in f.name][0], keep_default_na=False)
    others = {
        name: pd.read_csv(runs_for(pat, "test")[0], keep_default_na=False).set_index("id")["pred"]
        for name, pat in SYSTEMS.items()
        if name in ("TF-IDF + Ridge", "MiniLM zero-shot", "MiniLM fine-tuned (bi)")
    }
    test["source"] = "stsb-test"
    err = test[(test["pred"] - test["score"]).abs() > threshold].copy()
    paws = pd.read_csv([f for f in runs_for(best, "paws") if f"seed{seed}" in f.name][0], keep_default_na=False)
    paws["source"] = "paws"
    perr = paws[((paws["pred"] >= 2.5) != (paws["label"] == 1)) & ((paws["pred"] - paws["score"]).abs() > 2.5)]
    perr = perr.sample(min(40, len(perr)), random_state=seed)
    rows = []
    for _, r in pd.concat([err, perr]).iterrows():
        oth = {n: float(s.get(r["id"], np.nan)) for n, s in others.items()} if r["source"] == "stsb-test" else {}
        oth = {k: v for k, v in oth.items() if not np.isnan(v)}
        cats, note = annotate(r, oth)
        rows.append(
            {
                "id": r["id"],
                "source": r["source"],
                "genre": r.get("genre", ""),
                "s1": r["s1"],
                "s2": r["s2"],
                "gold": round(float(r["score"]), 3),
                "pred": round(float(r["pred"]), 3),
                "error": round(float(r["pred"] - r["score"]), 3),
                "direction": "over-estimation" if r["pred"] > r["score"] else "under-estimation",
                "auto_categories": "|".join(cats),
                "primary_category": cats[0],
                "auto_note": note,
                "validated_by_human": "",
                "human_categories": "",
                "human_comment": "",
            }
        )
    return pd.DataFrame(rows)


def statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Count errors per category (multi-label) and direction."""
    rows = []
    for cat in CATEGORIES:
        mask = df["auto_categories"].str.split("|").map(lambda c, cat=cat: cat in c)
        sub = df[mask]
        rows.append(
            {
                "category": cat,
                "n": len(sub),
                "over": int((sub.direction == "over-estimation").sum()),
                "under": int((sub.direction == "under-estimation").sum()),
                "share": len(sub) / max(len(df), 1),
                "mean_abs_error": float(sub.error.abs().mean()) if len(sub) else float("nan"),
                "stsb": int((sub.source == "stsb-test").sum()),
                "paws": int((sub.source == "paws").sum()),
            }
        )
    return pd.DataFrame(rows)


EXAMPLE_IDS = [
    "stsb-test-745", "stsb-test-721", "stsb-test-553", "stsb-test-176",
    "stsb-test-378", "stsb-test-1264", "stsb-test-305", "paws-5162",
]


def _tex_escape(s: str) -> str:
    """Escape LaTeX special characters in example sentences."""
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\~{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    return s


def examples_table(df: pd.DataFrame) -> None:
    """LaTeX table of the commented examples (values read from the annotation sheet)."""
    rows = []
    for k, eid in enumerate(EXAMPLE_IDS, 1):
        r = df[df.id == eid].iloc[0]
        cats = ", ".join(LABELS[c] for c in r.auto_categories.split("|"))
        rows.append(f"E{k} & {_tex_escape(r.s1)} & {_tex_escape(r.s2)} & {r.gold:.2f} & {r.pred:.2f} & {cats} \\\\")
    body = (
        "\\begin{table*}[t]\\centering\\small\n\\begin{tabular}{@{}lp{4.6cm}p{4.6cm}rrp{2.6cm}@{}}\n\\toprule\n"
        "& Sentence 1 & Sentence 2 & Gold & Pred. & Auto categories \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\caption{Commented errors of the cross-encoder (seed 42). "
        "Gold and predictions from \\texttt{results/error\\_annotations.csv}.}\n\\label{tab:examples}\n\\end{table*}\n"
    )
    (ROOT / "report" / "tables" / "error_examples.tex").write_text(body, encoding="utf-8")


def main() -> None:
    """Write annotation sheet and statistics."""
    df = collect_errors()
    df.to_csv(RES / "error_annotations.csv", index=False, encoding="utf-8")
    examples_table(df)
    st = statistics(df)
    (RES / "tables").mkdir(exist_ok=True)
    st.to_csv(RES / "tables" / "error_stats.csv", index=False)
    summary = {
        "n_errors": len(df),
        "n_stsb": int((df.source == "stsb-test").sum()),
        "n_paws": int((df.source == "paws").sum()),
        "over": int((df.direction == "over-estimation").sum()),
        "under": int((df.direction == "under-estimation").sum()),
        "stsb_error_rate": float((df.source == "stsb-test").sum() / 1379),
        "by_genre": df[df.source == "stsb-test"].genre.value_counts().to_dict(),
        "multi_label_share": float(df.auto_categories.str.contains(r"\|").mean()),
    }
    test = pd.read_csv(ROOT / "data" / "processed" / "stsb_test.csv", keep_default_na=False)
    sts = df[df.source == "stsb-test"]
    for g, n in test.genre.value_counts().items():
        summary[f"rate_{g}"] = float((sts.genre == g).sum() / n)
    summary["stsb_over"] = int((sts.direction == "over-estimation").sum())
    summary["stsb_under"] = int((sts.direction == "under-estimation").sum())
    noise = sts.auto_categories.str.contains("annotation_noise")
    summary["noise_only"] = int((sts.auto_categories == "annotation_noise").sum())
    summary["noise_any"] = int(noise.sum())
    save_json(summary, RES / "tables" / "error_summary.json")
    to_tex(
        pd.DataFrame(
            {
                "Phenomenon": st.category.map(LABELS),
                "$n$": st.n,
                "Over": st.over,
                "Under": st.under,
                "STS-B": st.stsb,
                "PAWS": st.paws,
                "Mean $|$err$|$": st.mean_abs_error.map(lambda x: "--" if np.isnan(x) else f"{x:.2f}"),
            }
        ),
        ROOT / "report" / "tables" / "errors.tex",
        f"Pre-annotated errors of the cross-encoder (seed 42): {summary['n_stsb']} STS-B test pairs with "
        f"$|\\hat y - y|>1$ and {summary['n_paws']} misclassified PAWS pairs. Categories are multi-label "
        "(a pair can count in several rows).",
        "tab:errors",
        "lrrrrrr",
    )
    print(summary)


if __name__ == "__main__":
    main()
