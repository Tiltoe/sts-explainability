"""Draw every figure of the report from files in ``results/`` (CPU, no weights).

python report/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 200}
)
BLUE, ORANGE, GREY, GREEN, RED = "#2a6fbb", "#d9822b", "#8a8a8a", "#3b8f5a", "#c0392b"


def fig_data_size() -> None:
    """Dev Spearman vs training-set fraction for both architectures."""
    df = pd.read_csv(RES / "tables" / "ablation_data_size.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for kind, color, name in (
        ("bi", BLUE, "Bi-encoder (MiniLM-L6)"),
        ("cross", ORANGE, "Cross-encoder (DeBERTa-v3-small)"),
    ):
        d = df[df.model == kind]
        ax.errorbar(
            d.n_train, d.dev_spearman, yerr=d.dev_spearman_std, marker="o", ms=3, capsize=2, color=color, label=name
        )
    zs = pd.read_csv(RES / "tables" / "ablation_pooling.csv").set_index("pooling").loc["mean", "zero_shot"]
    ax.axhline(zs, ls="--", color=GREY, lw=1, label="MiniLM zero-shot")
    ax.set_xscale("log")
    ax.set_xticks([575, 1437, 2874, 5749], ["575\n(10%)", "1.4k\n(25%)", "2.9k\n(50%)", "5.7k\n(100%)"])
    ax.set_ylabel("Dev Spearman ×100")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(FIG / "data_size.pdf")


def fig_scatter() -> None:
    """Predicted vs gold on STS-B test for the cross-encoder (seed 42) and zero-shot MiniLM."""
    files = {
        "MiniLM zero-shot": next(RES.glob("predictions/baseline__zeroshot_mean__test.csv")),
        "Cross-encoder (seed 42)": next(RES.glob("predictions/final__cross_*seed42__test.csv")),
    }
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, (name, f) in zip(axes, files.items()):
        d = pd.read_csv(f)
        err = (d.pred - d.score).abs() > 1
        ax.scatter(d.score[~err], d.pred[~err], s=3, alpha=0.35, color=BLUE)
        ax.scatter(d.score[err], d.pred[err], s=4, alpha=0.6, color=RED, label=f"|err|>1 (n={err.sum()})")
        ax.plot([0, 5], [0, 5], color="k", lw=0.7)
        ax.set_title(name)
        ax.set_xlabel("gold")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    axes[0].set_ylabel("predicted")
    fig.savefig(FIG / "scatter.pdf")


def fig_faithfulness() -> None:
    """Comprehensiveness and sufficiency per explanation method."""
    df = pd.read_csv(RES / "tables" / "explain_faithfulness.csv")
    from src.analysis import METHOD_NAMES

    df["label"] = df.model.map({"bi": "[Bi] ", "ce": "[Cross] "}) + df.method.map(METHOD_NAMES).str.replace(
        r"^(Bi|Cross): ", "", regex=True
    )
    df = df.sort_values(["model", "comprehensiveness"])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    y = np.arange(len(df))
    for ax, k, title in (
        (axes[0], "comprehensiveness", "Comprehensiveness ↑"),
        (axes[1], "sufficiency", "Sufficiency ↓"),
    ):
        colors = [GREY if m == "random" else (BLUE if mod == "bi" else ORANGE) for m, mod in zip(df.method, df.model)]
        ax.barh(y, df[k], xerr=[df[k] - df[f"{k}_lo"], df[f"{k}_hi"] - df[k]], color=colors, capsize=2)
        ax.set_title(title)
        ax.set_xlabel("|Δ score| (0–5 scale)")
    axes[0].set_yticks(y, df.label)
    fig.savefig(FIG / "faithfulness.pdf")


def fig_example() -> None:
    """Alignment heatmap + word labels for the negation and PAWS examples."""
    ex = json.loads((RES / "explain_examples.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for ax, key in zip(axes, ("negation", "paws")):
        e = ex[key]
        sim = np.array(e["sim"])
        im = ax.imshow(sim, cmap="RdYlGn", vmin=0, vmax=1)
        ax.set_xticks(range(len(e["words2"])), e["words2"], rotation=60, ha="right")
        ax.set_yticks(range(len(e["words1"])), e["words1"])
        ax.set_title(f"{key}: bi {e['score']:.2f}, cross {e['cross_score']:.2f}", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.7, label="cosine")
    fig.savefig(FIG / "alignment_examples.pdf")


def fig_errors() -> None:
    """Error categories split by direction."""
    st = pd.read_csv(RES / "tables" / "error_stats.csv")
    st = st[st.n > 0].sort_values("n")
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.barh(st.category, st.over, color=RED, label="over-estimation")
    ax.barh(st.category, st.under, left=st.over, color=BLUE, label="under-estimation")
    ax.set_xlabel("errors (multi-label)")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(FIG / "errors.pdf")


if __name__ == "__main__":
    for f in (fig_data_size, fig_scatter, fig_faithfulness, fig_example, fig_errors):
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as err:
            print("skip", f.__name__, err)
