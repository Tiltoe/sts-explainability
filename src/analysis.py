"""Recompute every table of the README / report from saved predictions (CPU only).

``python -m src.analysis`` reads ``results/predictions/*.csv``, ``results/runs.jsonl``
and the explanation CSVs, and writes ``results/tables/*.csv`` plus the LaTeX
fragments in ``report/tables/*.tex`` included by the report.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models.utils import ROOT, load_config, save_json
from src.evaluation import breakdown, compare_systems, mean_std, paws_metrics, score_metrics

RES = ROOT / "results"
PRED = RES / "predictions"
TAB = RES / "tables"
TEX = ROOT / "report" / "tables"

SYSTEMS = {
    "Jaccard (lemmas)": "baseline__jaccard",
    "TF-IDF cosine": "baseline__tfidf_cos",
    "TF-IDF + Ridge": "baseline__tfidf_ridge",
    "MiniLM zero-shot": "baseline__zeroshot_mean",
    "MiniLM fine-tuned (bi)": "final__bi_mean_*",
    "DeBERTa-v3-small (cross)": "final__cross_*",
}
SHORT = {
    "Jaccard (lemmas)": "Jaccard",
    "TF-IDF cosine": "TF-IDF",
    "TF-IDF + Ridge": "Ridge",
    "MiniLM zero-shot": "MiniLM-ZS",
    "MiniLM fine-tuned (bi)": "Bi-FT",
    "DeBERTa-v3-small (cross)": "Cross",
}


def runs_for(pattern: str, split: str) -> list[Path]:
    """Prediction files matching a run pattern for one split (one per seed)."""
    return sorted(PRED.glob(f"{pattern}__{split}.csv"))


def seed_of(path: Path) -> int | None:
    """Extract the seed from a run file name (None for deterministic runs)."""
    m = re.search(r"_seed(\d+)__", path.name)
    return int(m.group(1)) if m else None


def fmt(m: float, s: float, digits: int = 1) -> str:
    """``mean ± std`` (std omitted when 0, i.e. deterministic system)."""
    return f"{m:.{digits}f}" if s == 0 else f"{m:.{digits}f} ± {s:.{digits}f}"


def multi_seed_metrics(files: list[Path], fn) -> dict[str, tuple[float, float]]:  # noqa: ANN001
    """Apply a metric function to each seed's file and aggregate mean/std."""
    per = [fn(pd.read_csv(f, keep_default_na=False)) for f in files]
    return {k: mean_std([p[k] for p in per]) for k in per[0]}


def to_tex(df: pd.DataFrame, path: Path, caption: str, label: str, col_fmt: str | None = None) -> None:
    """Write a booktabs LaTeX table fragment."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = df.to_latex(index=False, escape=True, column_format=col_fmt or "l" + "r" * (df.shape[1] - 1))
    body = body.replace("±", r"$\pm$")
    path.write_text(
        "\\begin{table}[t]\n\\centering\\small\n"
        + body
        + f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n",
        encoding="utf-8",
    )


def save(df: pd.DataFrame, name: str) -> None:
    """Save a table as CSV in ``results/tables``."""
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)


# ---------------------------------------------------------------------------


def main_table() -> pd.DataFrame:
    """Dev / test / SICK / PAWS results of the six systems (mean ± std over seeds)."""
    rows = []
    for name, pat in SYSTEMS.items():
        rec = {"system": name, "seeds": len(runs_for(pat, "test"))}
        for split in ("dev", "test", "sick"):
            m = multi_seed_metrics(runs_for(pat, split), lambda d: score_metrics(d["score"], d["pred"]))
            for k in ("pearson", "spearman", "mse"):
                rec[f"{split}_{k}"], rec[f"{split}_{k}_std"] = m[k]
        m = multi_seed_metrics(runs_for(pat, "paws"), lambda d: paws_metrics(d["label"], d["pred"]))
        for k in ("auc", "acc@2.5", "mean_pos", "mean_neg"):
            rec[f"paws_{k}"], rec[f"paws_{k}_std"] = m[k]
        rows.append(rec)
    df = pd.DataFrame(rows)
    save(df, "main_results")
    tex = pd.DataFrame(
        {
            "System": df["system"],
            "Dev $\\rho$": [fmt(a, b) for a, b in zip(df.dev_spearman, df.dev_spearman_std)],
            "Test $r$": [fmt(a, b) for a, b in zip(df.test_pearson, df.test_pearson_std)],
            "Test $\\rho$": [fmt(a, b) for a, b in zip(df.test_spearman, df.test_spearman_std)],
            "Test MSE": [fmt(a, b, 2) for a, b in zip(df.test_mse, df.test_mse_std)],
        }
    )
    to_tex(
        tex,
        TEX / "main.tex",
        "STS-B results (Pearson $r$ and Spearman $\\rho$ $\\times100$, MSE on the 0--5 "
        "scale). Neural models: mean $\\pm$ std over 3 seeds; other systems are deterministic.",
        "tab:main",
    )
    ood = pd.DataFrame(
        {
            "System": df["system"],
            "SICK-R $r$": [fmt(a, b) for a, b in zip(df.sick_pearson, df.sick_pearson_std)],
            "SICK-R $\\rho$": [fmt(a, b) for a, b in zip(df.sick_spearman, df.sick_spearman_std)],
            "PAWS AUC": [fmt(a, b) for a, b in zip(df.paws_auc, df.paws_auc_std)],
            "PAWS $\\bar s_{+}$": [fmt(a, b, 2) for a, b in zip(df.paws_mean_pos, df.paws_mean_pos_std)],
            "PAWS $\\bar s_{-}$": [fmt(a, b, 2) for a, b in zip(df.paws_mean_neg, df.paws_mean_neg_std)],
        }
    )
    to_tex(
        ood,
        TEX / "ood.tex",
        "Out-of-domain stress tests (no training on these sets). PAWS: ROC-AUC $\\times100$ "
        "of the score for the paraphrase label, and mean predicted score of paraphrases ($+$) and "
        "non-paraphrases ($-$).",
        "tab:ood",
    )
    return df


def load_runs() -> list[dict]:
    """All JSON lines of ``results/runs.jsonl``."""
    path = RES / "runs.jsonl"
    return [json.loads(x) for x in open(path, encoding="utf-8")] if path.exists() else []


def hp_table() -> pd.DataFrame:
    """Dev grid search results."""
    runs = [r for r in load_runs() if r["stage"] == "hp"]
    df = pd.DataFrame(
        [
            {
                "model": "bi" if r["kind"] == "bi" else "cross",
                "lr": r["lr"],
                "epochs": r["epochs"],
                "batch_size": r["batch_size"],
                "dev_pearson": r["dev_pearson"],
                "dev_spearman": r["dev_spearman"],
                "train_time_s": r["train_time_s"],
            }
            for r in runs
        ]
    )
    df = df.sort_values(["model", "dev_spearman"], ascending=[True, False])
    save(df, "hp_search")
    tex = df.copy()
    tex["lr"] = tex["lr"].map(lambda x: f"{x:.0e}")
    tex["dev_pearson"] = tex["dev_pearson"].map(lambda x: f"{x:.2f}")
    tex["dev_spearman"] = tex["dev_spearman"].map(lambda x: f"{x:.2f}")
    tex["train_time_s"] = tex["train_time_s"].map(lambda x: f"{x:.0f}")
    tex.columns = ["Model", "LR", "Ep.", "BS", "Dev $r$", "Dev $\\rho$", "Time (s)"]
    to_tex(
        tex,
        TEX / "hp.tex",
        "Hyper-parameter search on STS-B dev (seed 42), sorted by dev Spearman. "
        "The first row of each model is the configuration retained.",
        "tab:hp",
    )
    return df


def _dev_spearman_files(files: list[Path]) -> tuple[float, float, int]:
    """Mean/std of dev Spearman over prediction files."""
    vals = [score_metrics(*(lambda d: (d["score"], d["pred"]))(pd.read_csv(f)))["spearman"] for f in files]
    m, s = mean_std(vals)
    return m, s, len(vals)


def ablation_tables() -> dict[str, pd.DataFrame]:
    """Pooling, fine-tuning, data-size and architecture ablations (dev)."""
    out = {}
    rows = []
    for pooling in ("mean", "cls", "max"):
        zm, zs, _ = _dev_spearman_files(runs_for(f"baseline__zeroshot_{pooling}", "dev"))
        pat = "final__bi_mean_*" if pooling == "mean" else f"ablation__bi_{pooling}_*_frac1_*"
        fm, fs, n = _dev_spearman_files(runs_for(pat, "dev"))
        rows.append({"pooling": pooling, "zero_shot": zm, "fine_tuned": fm, "fine_tuned_std": fs, "seeds": n})
    out["pooling"] = pd.DataFrame(rows)
    rows = []
    for kind, final in (("bi", "final__bi_mean_*"), ("cross", "final__cross_*")):
        for frac in (0.1, 0.25, 0.5, 1.0):
            pat = (
                final
                if frac == 1.0
                else (f"ablation__bi_mean_*_frac{frac:g}_*" if kind == "bi" else f"ablation__cross_*_frac{frac:g}_*")
            )
            m, s, n = _dev_spearman_files(runs_for(pat, "dev"))
            rows.append(
                {
                    "model": kind,
                    "fraction": frac,
                    "n_train": int(round(frac * 5749)),
                    "dev_spearman": m,
                    "dev_spearman_std": s,
                    "seeds": n,
                }
            )
    out["data_size"] = pd.DataFrame(rows)
    for k, v in out.items():
        save(v, f"ablation_{k}")
    p = out["pooling"]
    to_tex(
        pd.DataFrame(
            {
                "Pooling": p["pooling"],
                "Zero-shot $\\rho$": p["zero_shot"].map(lambda x: f"{x:.1f}"),
                "Fine-tuned $\\rho$": [fmt(a, b) for a, b in zip(p.fine_tuned, p.fine_tuned_std)],
            }
        ),
        TEX / "abl_pooling.tex",
        "Ablation 1 (pooling) and 2 (fine-tuning): MiniLM bi-encoder, dev Spearman "
        "$\\times100$. Only the pooling (row) or the fine-tuning (column) changes.",
        "tab:pooling",
    )
    d = out["data_size"].pivot(index="fraction", columns="model", values=["dev_spearman", "dev_spearman_std"])
    to_tex(
        pd.DataFrame(
            {
                "Train fraction": [f"{int(f * 100)}\\%" for f in d.index],
                "Pairs": [int(round(f * 5749)) for f in d.index],
                "Bi-encoder $\\rho$": [fmt(a, b) for a, b in zip(d["dev_spearman"]["bi"], d["dev_spearman_std"]["bi"])],
                "Cross-encoder $\\rho$": [
                    fmt(a, b) for a, b in zip(d["dev_spearman"]["cross"], d["dev_spearman_std"]["cross"])
                ],
            }
        ),
        TEX / "abl_data.tex",
        "Ablation 3: training-set size (score-stratified subsample), dev Spearman "
        "$\\times100$, mean $\\pm$ std over 3 seeds.",
        "tab:datasize",
    )
    return out


def significance() -> pd.DataFrame:
    """Paired bootstrap (Spearman) + Williams tests between adjacent systems on test."""
    names = list(SYSTEMS)
    pairs = [(names[i + 1], names[i]) for i in range(len(names) - 1)] + [(names[5], names[3]), (names[4], names[2])]
    rows = []
    for a, b in pairs:
        fa, fb = runs_for(SYSTEMS[a], "test"), runs_for(SYSTEMS[b], "test")
        # pair seed-by-seed when both are multi-seed, else broadcast the deterministic system
        n = max(len(fa), len(fb))
        for k in range(n):
            da = pd.read_csv(fa[min(k, len(fa) - 1)])
            db = pd.read_csv(fb[min(k, len(fb) - 1)])
            assert (da["id"] == db["id"]).all()
            res = compare_systems(da["score"], da["pred"], db["pred"], n_boot=2000, seed=k)
            seed = seed_of(fa[min(k, len(fa) - 1)]) or seed_of(fb[min(k, len(fb) - 1)])
            rows.append({"A": a, "B": b, "seed": seed, **res})
    df = pd.DataFrame(rows)
    save(df, "significance_test")
    agg = (
        df.groupby(["A", "B"], sort=False)
        .agg(
            diff=("diff", "mean"),
            lo=("diff_lo", "mean"),
            hi=("diff_hi", "mean"),
            p_boot_max=("p_value", "max"),
            p_will_max=("williams_p_spearman", "max"),
            p_will_pear_max=("williams_p_pearson", "max"),
            runs=("seed", "size"),
        )
        .reset_index()
    )
    save(agg, "significance_summary")

    def p_fmt(p: float) -> str:
        return "$<$0.001" if p < 0.001 else f"{p:.3f}"

    to_tex(
        pd.DataFrame(
            {
                "A vs B": [f"{SHORT[a]} vs {SHORT[b]}" for a, b in zip(agg.A, agg.B)],
                "$\\Delta\\rho$": agg["diff"].map(lambda x: f"{x:+.1f}"),
                "95\\% CI": [f"[{lo:+.1f}, {hi:+.1f}]" for lo, hi in zip(agg.lo, agg.hi)],
                "$p$ boot.": agg.p_boot_max.map(p_fmt),
                "$p$ Williams ($\\rho$)": agg.p_will_max.map(p_fmt),
                "$p$ Williams ($r$)": agg.p_will_pear_max.map(p_fmt),
            }
        ),
        TEX / "significance.tex",
        "Significance on STS-B test. $\\Delta\\rho$: Spearman difference "
        "($\\times100$) A$-$B, with the paired-bootstrap 95\\% CI (2,000 resamples), averaged over the "
        "seed-matched comparisons; $p$-values are the \\emph{largest} over the 3 seeds (conservative).",
        "tab:signif",
        "lrrrrr",
    )
    return agg


def breakdowns() -> dict[str, pd.DataFrame]:
    """Per-genre and per-gold-bin metrics on test, averaged over seeds."""
    out = {}
    for by in ("genre", "bin"):
        frames = []
        for name in ("TF-IDF + Ridge", "MiniLM zero-shot", "MiniLM fine-tuned (bi)", "DeBERTa-v3-small (cross)"):
            per = [breakdown(pd.read_csv(f, keep_default_na=False), by=by) for f in runs_for(SYSTEMS[name], "test")]
            mean = sum(per) / len(per)
            mean["system"] = name
            frames.append(mean.reset_index())
        df = pd.concat(frames)
        save(df, f"breakdown_{by}")
        out[by] = df
    g = out["genre"]
    piv = g.pivot(index="genre", columns="system", values="spearman")
    n = g.groupby("genre")["n"].first()
    to_tex(
        pd.DataFrame(
            {
                "Genre": piv.index,
                "$n$": n.loc[piv.index].astype(int).values,
                **{
                    SHORT[c]: piv[c].map(lambda x: f"{x:.1f}").values
                    for c in [
                        "TF-IDF + Ridge",
                        "MiniLM zero-shot",
                        "MiniLM fine-tuned (bi)",
                        "DeBERTa-v3-small (cross)",
                    ]
                },
            }
        ),
        TEX / "genre.tex",
        "Test Spearman $\\times100$ by genre (neural models averaged over seeds).",
        "tab:genre",
    )
    b = out["bin"]
    cross = b[b.system == "DeBERTa-v3-small (cross)"].set_index("bin")
    bi = b[b.system == "MiniLM fine-tuned (bi)"].set_index("bin")
    to_tex(
        pd.DataFrame(
            {
                "Gold range": cross.index,
                "$n$": cross["n"].astype(int).values,
                "Cross MAE": cross["mae"].map(lambda x: f"{x:.2f}").values,
                "Cross bias": cross["bias"].map(lambda x: f"{x:+.2f}").values,
                "Bi-FT MAE": bi.loc[cross.index, "mae"].map(lambda x: f"{x:.2f}").values,
                "Bi-FT bias": bi.loc[cross.index, "bias"].map(lambda x: f"{x:+.2f}").values,
            }
        ),
        TEX / "bins.tex",
        "Test error by gold-score range (MAE and mean signed error = bias; positive = "
        "over-estimation), averaged over seeds.",
        "tab:bins",
    )
    return out


METHOD_NAMES = {
    "random": "Random",
    "bi_align_divergence": "Bi: alignment divergence",
    "bi_align_agreement": "Bi: alignment agreement",
    "bi_occlusion": "Bi: occlusion",
    "ce_ig": "Cross: Integrated Gradients",
    "ce_occlusion": "Cross: occlusion",
    "ce_attention_last": "Cross: attention (last layer)",
    "ce_attention_mean": "Cross: attention (all layers)",
    "bi_align_divergence_greedy": "Bi: assigned-match divergence (greedy)",
    "bi_align_divergence_hungarian": "Bi: assigned-match divergence (Hungarian)",
}


def explanation_tables() -> dict[str, pd.DataFrame]:
    """Faithfulness, plausibility and level-comparison tables."""
    out = {}
    fpath = RES / "explain_faithfulness_dev.csv"
    if fpath.exists():
        fa = pd.read_csv(fpath)
        rng = np.random.default_rng(0)
        rows = []
        for (model, method), g in fa.groupby(["model", "method"]):
            rec = {"model": model, "method": method, "n": len(g)}
            for k in ("comprehensiveness", "sufficiency", "deletion_auc", "insertion_auc"):
                v = g[k].to_numpy()
                boots = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
                rec[k], rec[f"{k}_lo"], rec[f"{k}_hi"] = v.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)
            rows.append(rec)
        df = pd.DataFrame(rows)
        save(df, "explain_faithfulness")
        out["faithfulness"] = df
        t = df.copy()
        t["Model"] = t["model"].map({"bi": "Bi-FT", "ce": "Cross"})
        t["Method"] = t["method"].map(METHOD_NAMES)
        to_tex(
            pd.DataFrame(
                {
                    "Model": t.Model,
                    "Explanation": t.Method,
                    "Comp. $\\uparrow$": t.comprehensiveness.map(lambda x: f"{x:.2f}"),
                    "Suff. $\\downarrow$": t.sufficiency.map(lambda x: f"{x:.2f}"),
                    "Del. AUC $\\uparrow$": t.deletion_auc.map(lambda x: f"{x:.2f}"),
                    "Ins. AUC $\\downarrow$": t.insertion_auc.map(lambda x: f"{x:.2f}"),
                }
            ),
            TEX / "faithfulness.tex",
            "Faithfulness on 300 STS-B dev pairs (absolute score change on the "
            "0--5 scale when words are deleted; comprehensiveness/sufficiency averaged over "
            "$k\\in\\{10,20,30,50\\}\\%$).",
            "tab:faith",
            "llrrrr",
        )
    ppath = RES / "explain_plausibility_esnli.csv"
    if ppath.exists():
        pl = pd.read_csv(ppath)
        # Signed attributions (IG, occlusion) are ranked by magnitude; similarity-based scores as is.
        signed = pl["method"].isin(["ce_ig", "ce_occlusion", "bi_occlusion"])
        pl = pl[(signed & (pl["variant"] == "abs")) | (~signed & (pl["variant"] == "signed"))]
        agg = pl.groupby(["method", "variant", "label"])[["token_f1", "auprc"]].mean().reset_index()
        allr = pl.groupby(["method", "variant"])[["token_f1", "auprc"]].mean().reset_index()
        allr["label"] = "all"
        df = pd.concat([agg, allr])
        save(df, "explain_plausibility")
        out["plausibility"] = df
        piv = df.pivot_table(index="method", columns="label", values=["auprc", "token_f1"])
        order = [m for m in METHOD_NAMES if m in piv.index]
        to_tex(
            pd.DataFrame(
                {
                    "Explanation": [METHOD_NAMES[m] for m in order],
                    **{
                        f"AUPRC {lab[:4]}.": [f"{piv.loc[m, ('auprc', lab)]:.3f}" for m in order]
                        for lab in ("entailment", "neutral", "contradiction")
                    },
                    "AUPRC all": [f"{piv.loc[m, ('auprc', 'all')]:.3f}" for m in order],
                    "Tok-F1 all": [f"{piv.loc[m, ('token_f1', 'all')]:.3f}" for m in order],
                }
            ),
            TEX / "plausibility.tex",
            "Plausibility against e-SNLI human highlights (500 test pairs, union "
            "of annotators). Token-F1 uses the top-$k$ words with $k$ = mean rationale length; signed "
            "attributions are ranked by absolute value.",
            "tab:plaus",
            "lrrrrr",
        )
    lpath = RES / "explain_levels_dev.csv"
    if lpath.exists():
        from src.evaluation import pearson, spearman

        lv = pd.read_csv(lpath)
        rows = []
        for col, name in (
            ("hungarian_word_score", "Word (soft max-match F1)"),
            ("hungarian_assign_word", "Word (Hungarian 1-1 mean cos)"),
            ("greedy_assign_word", "Word (greedy 1-1 mean cos)"),
            ("hungarian_chunk_score", "Chunk (Hungarian)"),
            ("greedy_chunk_score", "Chunk (greedy)"),
            ("sentence_score", "Sentence (pooled cosine)"),
        ):
            rows.append(
                {
                    "level": name,
                    "pearson": 100 * pearson(lv.score, lv[col]),
                    "spearman": 100 * spearman(lv.score, lv[col]),
                }
            )
        df = pd.DataFrame(rows)
        frac = {
            m: {lab: lv[f"{m}_frac_{lab}"].mean() for lab in ("aligned", "partial", "unaligned")}
            for m in ("greedy", "hungarian")
        }
        save_json(
            {
                "label_fractions": frac,
                "n": len(lv),
                "greedy_vs_hungarian_assign_diff_mean": float(
                    (lv.hungarian_assign_word - lv.greedy_assign_word).mean()
                ),
                "share_pairs_where_alignments_differ": float(
                    (lv.hungarian_assign_word - lv.greedy_assign_word).abs().gt(1e-6).mean()
                ),
            },
            RES / "tables" / "alignment_stats.json",
        )
        save(df, "explain_levels")
        out["levels"] = df
        to_tex(
            pd.DataFrame(
                {
                    "Level": df.level,
                    "$r$": df.pearson.map(lambda x: f"{x:.1f}"),
                    "$\\rho$": df.spearman.map(lambda x: f"{x:.1f}"),
                }
            ),
            TEX / "levels.tex",
            f"Similarity derived from each alignment level vs. gold on {len(lv)} STS-B dev "
            "pairs (fine-tuned MiniLM embeddings).",
            "tab:levels",
            "lrr",
        )
    return out


def main() -> None:
    """Build every table."""
    load_config()
    main_table()
    hp_table()
    ablation_tables()
    significance()
    breakdowns()
    explanation_tables()
    print("tables written to", TAB, "and", TEX)


if __name__ == "__main__":
    main()
