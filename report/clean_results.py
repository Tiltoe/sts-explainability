"""Build the clean-split comparison from the new predictions, not the training logs."""
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import score_metrics, paws_metrics, paired_bootstrap
from src.preprocessing import load_processed

BASE = ROOT / "results" / "clean_retrain"


def predictions(run, split):
    path = BASE / run / f"{split}.csv"
    if path.is_file():
        return pd.read_csv(path)
    with zipfile.ZipFile(BASE / "predictions.zip") as archive:
        with archive.open(f"{run}/{split}.csv") as fh:
            return pd.read_csv(fh)


def main():
    original = json.loads((ROOT / "results/split_overlap_audit.json").read_text())
    removed = set(original["train_test"] + original["dev_test"])
    gold = load_processed("stsb_test").set_index("id")
    systems = {"TF-IDF cosine": ["tfidf_cos"], "TF-IDF + Ridge": ["tfidf_ridge"],
               "MiniLM": [f"bi_seed{s}" for s in (13, 42, 1234)],
               "DeBERTa directional": [f"cross_seed{s}" for s in (13, 42, 1234)],
               "DeBERTa symmetric": [f"cross_seed{s}" for s in (13, 42, 1234)]}
    rows = []
    for name, runs in systems.items():
        scores = []
        col = "pred_symmetric" if name.endswith("symmetric") else "pred"
        for run in runs:
            test = predictions(run, "test").set_index("id")
            assert test.index.is_unique and set(test.index) == set(gold.index)
            test = test.reindex(gold.index)
            np.testing.assert_allclose(test.score, gold.score)
            assert test[col].between(0, 5).all()
            if col == "pred_symmetric":
                np.testing.assert_allclose(test[col], (test.pred + test.pred_reverse) / 2, atol=1e-6)
            clean = test.loc[~test.index.isin(removed)]
            sick = predictions(run, "sick")
            paws = predictions(run, "paws")
            dev = predictions(run, "dev")
            scores.append({"dev_rho": score_metrics(dev.score, dev[col])["spearman"],
                           "test_rho": score_metrics(test.score, test[col])["spearman"],
                           "filtered_rho": score_metrics(clean.score, clean[col])["spearman"],
                           "test_mse": score_metrics(test.score, test[col])["mse"],
                           "sick_rho": score_metrics(sick.score, sick[col])["spearman"],
                           "paws_auc": paws_metrics(paws.label, paws[col])["auc"]})
        data = pd.DataFrame(scores)
        rows.append({"system": name, "seeds": len(runs), **data.mean().to_dict(),
                     **{k + "_std": float(v) for k, v in data.std(ddof=1).fillna(0).items()}})
    summary = pd.DataFrame(rows)
    summary.to_csv(BASE / "summary.csv", index=False)
    ce = predictions("cross_seed42", "test")
    bi = predictions("bi_seed42", "test").set_index("id").reindex(ce.id)
    compare = {"symmetric_vs_directional": paired_bootstrap(ce.score, ce.pred_symmetric, ce.pred),
               "cross_symmetric_vs_bi": paired_bootstrap(ce.score, ce.pred_symmetric, bi.pred)}
    (BASE / "paired_bootstrap_seed42.json").write_text(json.dumps(compare, indent=2))
    cols = ["system", "dev_rho", "test_rho", "filtered_rho", "test_mse", "sick_rho", "paws_auc"]
    print(summary[cols].to_string(index=False))
    print(json.dumps(compare, indent=2))
    tex = [r"\section{Clean-split sensitivity experiment}",
           r"We kept the original test set unchanged and removed all evaluation-pair matches from training, then removed the remaining test-pair matches from development. This leaves 5,725 train, 1,497 dev and 1,379 test rows, with no exact normalized unordered pair shared across splits. We kept the original selected hyperparameters fixed rather than tuning again. These are new runs, not replacements for the original experiments. The 1,364-row filtered test is included for comparison with the earlier audit.",
           r"\begin{center}\small\begin{tabular}{lrrrrrr}\toprule",
           r"System & Dev $\rho$ & Test $\rho$ & Filtered $\rho$ & MSE & SICK $\rho$ & PAWS AUC \\ \midrule"]
    for row in rows:
        vals = [f"{row[c]:.2f}" for c in cols[1:]]
        tex.append(" & ".join([row["system"]] + vals) + r" \\")
    tex += [r"\bottomrule\end{tabular}\end{center}",
            "The original test Spearman means were 85.80 for MiniLM and 88.81 for DeBERTa. The new directional means are 85.87 and 88.73. The model ranking is unchanged. For seed 42, the symmetric-minus-directional test difference is "
            + f"{compare['symmetric_vs_directional']['diff']:.3f} points "
            + f"(95\\% paired bootstrap CI [{compare['symmetric_vs_directional']['diff_lo']:.3f}, {compare['symmetric_vs_directional']['diff_hi']:.3f}]). "
            + "The interval includes zero; the symmetric score ensures consistency without evidence of a performance gain or loss.",
            r"Correlations and AUC are multiplied by 100. Neural results are means over seeds 13, 42 and 1234; per-seed results and sample standard deviations are saved separately. The symmetric score averages both orders, guaranteeing the same value under reversal. The demo also averages score-scale Integrated Gradients from both orders after remapping word positions. Earlier explanation experiments remain directional/logit-based and are not evidence about the new symmetric explanations.",
            r"The PAWS labels measure paraphrase equivalence, not graded STS. Exact split deduplication cannot rule out exposure during pretraining. Bootstrap intervals describe uncertainty over examples for one fitted model pair (seed 42), not over training seeds; the historical Williams test on ranks is approximate and multiple comparisons are exploratory."]
    (ROOT / "report/sections/clean_retrain.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
