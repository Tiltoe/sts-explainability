"""Fill the generated blocks of README.md from files in ``results/`` (no number is typed by hand).

Usage: ``python report/fill_readme.py`` (after ``python -m src.analysis`` and ``python -m src.errors``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAB = RES / "tables"


def data_stats() -> str:
    """Dataset sizes and basic statistics."""
    d = json.loads((RES / "data_stats.json").read_text(encoding="utf-8"))
    rows = ["| Split | Pairs | Mean tokens / sentence | Details |", "|---|---|---|---|"]
    for key, name in [("stsb_train", "STS-B train"), ("stsb_dev", "STS-B dev"), ("stsb_test", "STS-B test")]:
        s = d[key]
        genres = ", ".join(f"{g} {n}" for g, n in s["genres"].items())
        rows.append(f"| {name} | {s['pairs']:,} | {s['mean_tokens']:.1f} | "
                    f"mean score {s['score_mean']:.2f}; {genres} |")
    s = d["sick"]
    rows.append(f"| SICK-R (OOD) | {s['pairs']:,} | {s['mean_tokens']:.1f} | "
                f"mean score {s['score_mean']:.2f} (rescaled 0–5) |")
    s = d["paws"]
    rows.append(f"| PAWS (OOD) | {s['pairs']:,} | {s['mean_tokens']:.1f} | paraphrase {s['labels']['1']}, "
                f"non-paraphrase {s['labels']['0']} |")
    s = d["esnli"]
    labs = ", ".join(f"{k} {v}" for k, v in s["labels"].items())
    rows.append(f"| e-SNLI test sample | {s['pairs']:,} | {s['mean_tokens']:.1f} | {labs} |")
    return "\n".join(rows)


def hp() -> str:
    """Best configuration and spread of the dev grid per model."""
    df = pd.read_csv(TAB / "hp_search.csv")
    out = ["| Model | Configs | Best (lr, epochs, batch) | Best dev ρ | Worst dev ρ |", "|---|---|---|---|---|"]
    for m, g in df.groupby("model", sort=False):
        b = g.loc[g.dev_spearman.idxmax()]
        w = g.dev_spearman.min()
        out.append(f"| {m} | {len(g)} | {b.lr:g}, {int(b.epochs)}, {int(b.batch_size)} | "
                   f"{b.dev_spearman:.1f} | {w:.1f} |")
    out.append("")
    out.append("Full table: `results/tables/hp_search.csv` (and appendix table in `report.pdf`).")
    return "\n".join(out)


def evaluation() -> str:
    """Significance, explanation and error-analysis summary."""
    sig = pd.read_csv(TAB / "significance_summary.csv")
    lines = ["**Significance (test, paired bootstrap on Spearman, 95% CI; Williams test).**", "",
             "| A vs B | Δρ | 95% CI | p (bootstrap) | p (Williams) |", "|---|---|---|---|---|"]
    for _, r in sig.iterrows():
        pb = "< 0.001" if r.p_boot_max < 0.001 else f"{r.p_boot_max:.3f}"
        pw = "< 0.001" if r.p_will_max < 0.001 else f"{r.p_will_max:.3f}"
        lines.append(f"| {r.A} vs {r.B} | {r['diff']:+.1f} | [{r.lo:+.1f}, {r.hi:+.1f}] | {pb} | {pw} |")

    vs = pd.read_csv(TAB / "explain_faithfulness_vs_random.csv")
    pl = pd.read_csv(TAB / "explain_plausibility.csv")
    pl = pl[pl.label == "all"].set_index("method")
    lines += ["", "**Explanations** (300 dev pairs for faithfulness, 500 e-SNLI pairs for plausibility; "
              "differences to a random ranking, 95% bootstrap CI).", "",
              "| Method | Δ comprehensiveness vs random | Δ sufficiency vs random | AUPRC e-SNLI |",
              "|---|---|---|---|"]
    for _, r in vs.iterrows():
        au = f"{pl.loc[r.method, 'auprc']:.2f}" if r.method in pl.index else "–"
        lines.append(f"| {r.method} | {r.comprehensiveness_diff:+.2f} [{r.comprehensiveness_lo:+.2f}, "
                     f"{r.comprehensiveness_hi:+.2f}] | {r.sufficiency_diff:+.2f} [{r.sufficiency_lo:+.2f}, "
                     f"{r.sufficiency_hi:+.2f}] | {au} |")
    if "random" in pl.index:
        lines.append(f"| random | 0 | 0 | {pl.loc['random', 'auprc']:.2f} |")
    lines.append("")
    lines.append("Higher comprehensiveness and *lower* sufficiency mean a more faithful ranking.")

    e = json.loads((TAB / "error_summary.json").read_text(encoding="utf-8"))
    lines += ["", f"**Errors** (best model, cross-encoder seed 42, |pred − gold| > 1): {e['n_stsb']} STS-B test pairs "
              f"({100 * e['stsb_error_rate']:.1f}%; {e['stsb_over']} over-, {e['stsb_under']} under-estimations) + "
              f"{e['n_paws']} PAWS pairs. Error rate per genre: forums {100 * e['rate_forums']:.0f}%, "
              f"news {100 * e['rate_news']:.0f}%, captions {100 * e['rate_captions']:.0f}%. "
              "Per-category counts: `results/tables/error_stats.csv`."]
    return "\n".join(lines)


def future() -> str:
    """Future work, tied to measured weaknesses."""
    pool = pd.read_csv(TAB / "ablation_pooling.csv").set_index("pooling")
    main = pd.read_csv(TAB / "main_results.csv") if (TAB / "main_results.csv").exists() else None
    paws = ""
    if main is not None and "paws_auc" in main.columns:
        paws = f" (best PAWS AUC is only {main.paws_auc.max():.1f})"
    return "\n".join([
        f"* **Word order / role inversion.** All models fail on PAWS{paws}; fine-tuning on STS-B makes it worse. "
        "Adding PAWS-style adversarial pairs (or a word-order auxiliary loss) is the first thing to try.",
        "* **Forums.** The forum genre has the highest error rate; more in-genre training data or "
        "domain-adaptive pre-training would help.",
        "* **Faithful explanations for the cross-encoder.** Integrated Gradients was less faithful than random "
        "on comprehensiveness; try other baselines (e.g. [MASK], blurred embeddings) or more steps.",
        f"* **Pooling.** Max pooling degrades after fine-tuning ({pool.loc['max', 'zero_shot']:.1f} → "
        f"{pool.loc['max', 'fine_tuned']:.1f} dev ρ); understanding why is open.",
        "* **Human validation** of `results/error_annotations.csv` and of the alignment labels (only automatic "
        "pre-annotation so far).",
        "* Larger encoders (DeBERTa-v3-base/large) and distillation of the cross-encoder into the bi-encoder.",
    ])


def main() -> None:
    """Rewrite each ``<!-- NAME:START --> ... <!-- NAME:END -->`` block of README.md."""
    blocks = {
        "KEY-RESULTS": (TAB / "readme_key_results.md").read_text(encoding="utf-8").strip(),
        "DATA-STATS": data_stats(),
        "HP": hp(),
        "EVAL": evaluation(),
        "FUTURE": future(),
    }
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    for name, body in blocks.items():
        pat = re.compile(rf"(<!-- {name}:START -->\n).*?(<!-- {name}:END -->)", re.S)
        if not pat.search(text):
            raise KeyError(name)
        text = pat.sub(lambda m, b=body: m.group(1) + b + "\n" + m.group(2), text)
    path.write_text(text, encoding="utf-8")
    print("README.md updated:", ", ".join(blocks))


if __name__ == "__main__":
    main()
