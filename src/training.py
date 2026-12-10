"""Hand-written PyTorch training loops and the experiment driver.

Usage (see the Makefile)::

    python -m src.training baselines          # models 1-3, dev + test + OOD
    python -m src.training hp                 # dev grid search (seed 42)
    python -m src.training final              # best configs x 3 seeds
    python -m src.training ablations          # pooling / data size, x 3 seeds

Every run writes per-example predictions to ``results/predictions`` and a
summary line to ``results/runs.jsonl``. The STS-B **test** split is only
predicted by the ``baselines`` and ``final`` stages; all choices are made on dev.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from models.advanced import BiEncoder, CrossEncoder
from models.utils import ROOT, get_device, load_config, set_seed
from src.evaluation import pearson, spearman
from src.preprocessing import load_processed, subsample_train

RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "predictions"
CKPT = ROOT / "checkpoints"


@dataclass
class TrainConfig:
    """Hyper-parameters of one fine-tuning run."""

    kind: str  # "bi" or "cross"
    model_name: str
    lr: float
    epochs: int
    batch_size: int
    seed: int
    pooling: str = "mean"
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    train_fraction: float = 1.0
    max_len: int = 128

    @property
    def name(self) -> str:
        """Unique, human-readable run identifier."""
        pool = f"_{self.pooling}" if self.kind == "bi" else ""
        return (
            f"{self.kind}{pool}_lr{self.lr:g}_ep{self.epochs}_bs{self.batch_size}"
            f"_frac{self.train_fraction:g}_seed{self.seed}"
        )


def _collate(batch: list[dict]) -> dict[str, list]:
    """Turn a list of row dicts into a dict of lists."""
    return {k: [b[k] for b in batch] for k in batch[0]}


def make_loader(df: pd.DataFrame, batch_size: int, seed: int, shuffle: bool = True) -> DataLoader:
    """Seeded DataLoader over ``(s1, s2, score)`` rows."""
    rows = df[["s1", "s2", "score"]].to_dict("records")
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, generator=gen, collate_fn=_collate)


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """AdamW without weight decay on biases and LayerNorm weights."""
    no_decay = ("bias", "LayerNorm.weight", "layernorm.weight", "norm.weight")
    groups = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr)


def bi_encoder_loss(model: BiEncoder, batch: dict[str, list]) -> torch.Tensor:
    """Cosine-similarity regression loss: ``MSE(cos(u, v), gold / 5)``."""
    cos = model(batch["s1"], batch["s2"])
    target = torch.tensor(batch["score"], dtype=cos.dtype, device=cos.device) / 5.0
    return nn.functional.mse_loss(cos, target)


def cross_encoder_loss(model: CrossEncoder, batch: dict[str, list]) -> torch.Tensor:
    """BCE-with-logits against the soft target ``gold / 5``."""
    logits = model(batch["s1"], batch["s2"])
    target = torch.tensor(batch["score"], dtype=logits.dtype, device=logits.device) / 5.0
    return nn.functional.binary_cross_entropy_with_logits(logits, target)


def train_model(
    model: nn.Module,
    loss_fn: Callable[[nn.Module, dict], torch.Tensor],
    train_df: pd.DataFrame,
    cfg: TrainConfig,
    device: str,
    dev_df: pd.DataFrame | None = None,
    log: bool = True,
) -> list[dict]:
    """Run the generic fine-tuning loop (AdamW + linear warm-up/decay + grad clipping).

    Args:
        model: :class:`BiEncoder` or :class:`CrossEncoder`.
        loss_fn: Function ``(model, batch) -> loss``.
        train_df: Training pairs.
        cfg: Hyper-parameters.
        device: Torch device.
        dev_df: Optional dev frame evaluated after each epoch.
        log: Print progress.

    Returns:
        Per-epoch history (train loss, dev Pearson/Spearman).
    """
    model.to(device)
    loader = make_loader(train_df, cfg.batch_size, cfg.seed)
    total = len(loader) * cfg.epochs
    opt = build_optimizer(model, cfg.lr, cfg.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
    use_amp = device == "cuda"
    history = []
    for epoch in range(cfg.epochs):
        model.train()
        losses = []
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = loss_fn(model, batch)
            opt.zero_grad(set_to_none=True)
            loss.float().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        rec = {"epoch": epoch + 1, "train_loss": float(np.mean(losses))}
        if dev_df is not None:
            pred = model.predict(dev_df["s1"].tolist(), dev_df["s2"].tolist())
            rec["dev_pearson"] = 100 * pearson(dev_df["score"], pred)
            rec["dev_spearman"] = 100 * spearman(dev_df["score"], pred)
        history.append(rec)
        if log:
            print(f"  [{cfg.name}] {rec}", flush=True)
    return history


def build_model(cfg: TrainConfig) -> nn.Module:
    """Instantiate a fresh model for a config (after seeding)."""
    if cfg.kind == "bi":
        return BiEncoder(cfg.model_name, pooling=cfg.pooling, max_len=cfg.max_len)
    return CrossEncoder(cfg.model_name, max_len=cfg.max_len)


def save_predictions(df: pd.DataFrame, pred: np.ndarray, run: str, split: str) -> Path:
    """Write per-example predictions (id, gold, prediction, metadata) to CSV."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    keep = [c for c in ("id", "s1", "s2", "score", "label", "genre") if c in df.columns]
    out = df[keep].copy()
    out["pred"] = pred
    path = PRED_DIR / f"{run}__{split}.csv"
    out.to_csv(path, index=False)
    return path


def logged_runs() -> set[str]:
    """Names of the runs already recorded in ``results/runs.jsonl``."""
    path = RESULTS / "runs.jsonl"
    if not path.exists():
        return set()
    return {json.loads(line)["run"] for line in open(path, encoding="utf-8") if line.strip()}


def log_run(record: dict) -> None:
    """Append a JSON line to ``results/runs.jsonl``."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def run_config(cfg: TrainConfig, stage: str, splits: tuple[str, ...], device: str, save_ckpt: bool = False) -> dict:
    """Train one configuration, predict the requested splits and log the run.

    Runs already present in ``results/runs.jsonl`` (same stage and name, with their
    checkpoint when one is required) are skipped, so a crashed stage can be resumed.
    """
    run = f"{stage}__{cfg.name}"
    if run in logged_runs() and (not save_ckpt or (CKPT / run).exists()):
        print(f"  skip {run} (already done)")
        return {}
    set_seed(cfg.seed)
    train = subsample_train(load_processed("stsb_train"), cfg.train_fraction, cfg.seed)
    dev = load_processed("stsb_dev")
    model = build_model(cfg)
    loss_fn = bi_encoder_loss if cfg.kind == "bi" else cross_encoder_loss
    t0 = time.time()
    hist = train_model(model, loss_fn, train, cfg, device, dev_df=dev)
    train_time = time.time() - t0
    record = {
        "stage": stage,
        "run": run,
        **asdict(cfg),
        "n_train": len(train),
        "train_time_s": train_time,
        "history": hist,
    }
    for split in splits:
        df = load_processed({"dev": "stsb_dev", "test": "stsb_test"}.get(split, split))
        pred = model.predict(df["s1"].tolist(), df["s2"].tolist())
        save_predictions(df, pred, run, split)
        if "score" in df.columns and split != "paws":
            record[f"{split}_pearson"] = 100 * pearson(df["score"], pred)
            record[f"{split}_spearman"] = 100 * spearman(df["score"], pred)
    if save_ckpt:
        model.save(CKPT / run)
    log_run(record)
    del model
    torch.cuda.empty_cache()
    return record


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_baselines(device: str) -> None:
    """Models 1-3: Jaccard, TF-IDF cosine, TF-IDF+Ridge, zero-shot MiniLM."""
    from models.baseline import (
        JaccardBaseline,
        SentenceParser,
        TfidfCosineBaseline,
        TfidfRidgeBaseline,
        ZeroShotBiEncoder,
    )
    from src.evaluation import score_metrics

    cfg = load_config()
    train, dev = load_processed("stsb_train"), load_processed("stsb_dev")
    data = {
        s: load_processed(n)
        for s, n in (("dev", "stsb_dev"), ("test", "stsb_test"), ("sick", "sick"), ("paws", "paws"))
    }
    parser = SentenceParser()

    # Ridge alpha selected on dev
    alpha_rows = []
    for alpha in cfg["baselines"]["ridge_alpha_grid"]:
        m = TfidfRidgeBaseline(alpha, parser).fit(train["s1"], train["s2"], train["score"])
        alpha_rows.append({"alpha": alpha, **score_metrics(dev["score"], m.predict(dev["s1"], dev["s2"]))})
    alpha_df = pd.DataFrame(alpha_rows)
    alpha_df.to_csv(RESULTS / "ridge_alpha_dev.csv", index=False)
    best_alpha = float(alpha_df.sort_values("spearman", ascending=False).iloc[0]["alpha"])
    ridge = TfidfRidgeBaseline(best_alpha, parser).fit(train["s1"], train["s2"], train["score"])
    pd.Series(ridge.coefficients()).to_csv(RESULTS / "ridge_coefficients.csv", header=["coef"])
    CKPT.mkdir(parents=True, exist_ok=True)
    ridge.parser = None  # spaCy objects are re-created lazily at load time
    with open(CKPT / "tfidf_ridge.pkl", "wb") as fh:
        pickle.dump(ridge, fh)
    ridge.parser = parser

    models = {
        "jaccard": JaccardBaseline(parser),
        "tfidf_cos": TfidfCosineBaseline().fit(list(train["s1"]) + list(train["s2"])),
        "tfidf_ridge": ridge,
    }
    for split, df in data.items():
        for name, m in models.items():
            save_predictions(df, m.predict(df["s1"].tolist(), df["s2"].tolist()), f"baseline__{name}", split)
    for pooling in ("mean", "cls", "max"):
        zs = ZeroShotBiEncoder(cfg["bi_encoder"]["model_name"], device=device, pooling=pooling)
        splits = data if pooling == "mean" else {"dev": dev}
        for split, df in splits.items():
            t0 = time.time()
            pred = zs.predict(df["s1"].tolist(), df["s2"].tolist())
            save_predictions(df, pred, f"baseline__zeroshot_{pooling}", split)
            print(f"zeroshot {pooling} {split}: {time.time() - t0:.1f}s")
    print("baselines done; ridge alpha =", best_alpha)


def stage_hp(device: str) -> None:
    """Dev grid search over lr / epochs / batch size (seed 42)."""
    cfg = load_config()
    for kind, key in (("bi", "bi_encoder"), ("cross", "cross_encoder")):
        grid = cfg["hp_search"][key]
        for lr, ep, bs in itertools.product(grid["lr"], grid["epochs"], grid["batch_size"]):
            tc = TrainConfig(
                kind,
                cfg[key]["model_name"],
                lr,
                ep,
                bs,
                seed=cfg["seed"],
                warmup_ratio=cfg[key]["warmup_ratio"],
                weight_decay=cfg[key]["weight_decay"],
            )
            run_config(tc, "hp", ("dev",), device)


def best_hp(kind: str) -> dict:
    """Best (lr, epochs, batch_size) of the HP stage according to dev Spearman."""
    runs = [json.loads(line) for line in open(RESULTS / "runs.jsonl", encoding="utf-8")]
    runs = [r for r in runs if r["stage"] == "hp" and r["kind"] == kind]
    best = max(runs, key=lambda r: r["dev_spearman"])
    return {"lr": best["lr"], "epochs": best["epochs"], "batch_size": best["batch_size"]}


def stage_final(device: str) -> None:
    """Best configuration of each neural model, trained with the 3 seeds."""
    cfg = load_config()
    for kind, key in (("bi", "bi_encoder"), ("cross", "cross_encoder")):
        hp = best_hp(kind)
        for seed in cfg["seeds"]:
            tc = TrainConfig(
                kind,
                cfg[key]["model_name"],
                seed=seed,
                **hp,
                warmup_ratio=cfg[key]["warmup_ratio"],
                weight_decay=cfg[key]["weight_decay"],
            )
            run_config(tc, "final", ("dev", "test", "sick", "paws"), device, save_ckpt=True)


def stage_ablations(device: str) -> None:
    """Pooling (bi-encoder) and training-set size (bi + cross), 3 seeds each, dev only."""
    cfg = load_config()
    for kind, key in (("bi", "bi_encoder"), ("cross", "cross_encoder")):
        hp = best_hp(kind)
        base = {
            "model_name": cfg[key]["model_name"],
            **hp,
            "warmup_ratio": cfg[key]["warmup_ratio"],
            "weight_decay": cfg[key]["weight_decay"],
        }
        for seed in cfg["seeds"]:
            if kind == "bi":
                for pooling in ("cls", "max"):  # "mean" == the final run
                    run_config(TrainConfig(kind, seed=seed, pooling=pooling, **base), "ablation", ("dev",), device)
            for frac in (0.1, 0.25, 0.5):  # 1.0 == the final run
                run_config(TrainConfig(kind, seed=seed, train_fraction=frac, **base), "ablation", ("dev",), device)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["baselines", "hp", "final", "ablations", "all"])
    ap.add_argument("--device", default=None, help="force cpu/cuda/mps")
    args = ap.parse_args()
    device = get_device(args.device)
    print("device:", device)
    stages = ["baselines", "hp", "final", "ablations"] if args.stage == "all" else [args.stage]
    for st in stages:
        {"baselines": stage_baselines, "hp": stage_hp, "final": stage_final, "ablations": stage_ablations}[st](device)


if __name__ == "__main__":
    main()
