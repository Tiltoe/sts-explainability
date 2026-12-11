"""Run a disjoint-split sensitivity experiment without replacing original outputs."""
import argparse
import json
import pickle

import numpy as np
import pandas as pd
import torch

from models.utils import ROOT, set_seed
from src.audit import pair_key
from src.evaluation import score_metrics, paws_metrics
from src.preprocessing import load_processed
from src.training import TrainConfig, build_model, train_model, bi_encoder_loss, cross_encoder_loss


def keys(frame):
    return [pair_key(a, b) for a, b in zip(frame.s1, frame.s2)]


def clean_splits(train, dev, test):
    """Keep test fixed, remove test overlaps from dev and all eval overlaps from train."""
    dev_keys, test_keys = set(keys(dev)), set(keys(test))
    train = train.loc[[k not in dev_keys | test_keys for k in keys(train)]].copy()
    dev = dev.loc[[k not in test_keys for k in keys(dev)]].copy()
    assert not set(keys(train)) & set(keys(dev))
    assert not set(keys(train)) & test_keys
    assert not set(keys(dev)) & test_keys
    return train, dev, test


def run(seed, kind, device):
    base = ROOT / "results" / "clean_retrain"
    name = f"{kind}_seed{seed}"
    out = base / name
    out.mkdir(parents=True, exist_ok=True)
    done = out / "metrics.json"
    checkpoint = ROOT / "checkpoints" / "clean_retrain" / name
    if done.exists() and (checkpoint / "sts_config.json").is_file():
        print(f"Already completed: {name}", flush=True)
        return
    raw_train, raw_dev, test = [load_processed("stsb_" + s) for s in ("train", "dev", "test")]
    train, dev, test = clean_splits(raw_train, raw_dev, test)
    old_keys = set(keys(raw_train)) | set(keys(raw_dev))
    clean_test = np.array([k not in old_keys for k in keys(test)])
    model_name = {"bi": "sentence-transformers/all-MiniLM-L6-v2", "cross": "microsoft/deberta-v3-small"}[kind]
    cfg = TrainConfig(kind, model_name, 5e-5, 2, 16, seed)
    set_seed(seed)
    model = build_model(cfg)
    history = train_model(model, bi_encoder_loss if kind == "bi" else cross_encoder_loss,
                          train, cfg, device, dev_df=dev)
    model.save(checkpoint)
    metrics = {"seed": seed, "kind": kind, "train": len(train),
               "split_sizes": {"train": len(train), "dev": len(dev), "test": len(test)},
               "history": history, "checkpoint": checkpoint.relative_to(ROOT).as_posix()}
    for split, frame in (("dev", dev), ("test", test), ("sick", load_processed("sick")),
                         ("paws", load_processed("paws"))):
        a, b = frame.s1.tolist(), frame.s2.tolist()
        pred = model.predict(a, b, batch_size=32)
        result = frame.copy()
        result["pred"] = pred
        measure = (lambda p: paws_metrics(frame.label, p)) if split == "paws" else (lambda p: score_metrics(frame.score, p))
        metrics[split] = {"forward": measure(pred)}
        if kind == "cross":
            reverse = model.predict(b, a, batch_size=32)
            sym = (pred + reverse) / 2
            gap = np.abs(pred - reverse)
            result["pred_reverse"], result["pred_symmetric"] = reverse, sym
            metrics[split].update(symmetric=measure(sym), mean_gap=float(gap.mean()),
                                  max_gap=float(gap.max()), share_above_0_5=float((gap > .5).mean()))
        if split == "test":
            metrics["test_filtered"] = {"forward": score_metrics(frame.score[clean_test], pred[clean_test])}
            if kind == "cross":
                metrics["test_filtered"]["symmetric"] = score_metrics(frame.score[clean_test], sym[clean_test])
        result.to_csv(out / f"{split}.csv", index=False)
    done.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    del model
    torch.cuda.empty_cache()


def run_lexical():
    """Refit training-dependent lexical baselines using the same held-out split."""
    from models.baseline import SentenceParser, TfidfCosineBaseline, TfidfRidgeBaseline
    raw_train, raw_dev, test = [load_processed("stsb_" + s) for s in ("train", "dev", "test")]
    train, dev, test = clean_splits(raw_train, raw_dev, test)
    old_keys = set(keys(raw_train)) | set(keys(raw_dev))
    clean_test = np.array([k not in old_keys for k in keys(test)])
    parser = SentenceParser()
    a, b = train.s1.tolist(), train.s2.tolist()
    models = {
        "tfidf_cos": TfidfCosineBaseline().fit(a + b),
        "tfidf_ridge": TfidfRidgeBaseline(.01, parser).fit(a, b, train.score),
    }
    for name, model in models.items():
        out = ROOT / "results" / "clean_retrain" / name
        out.mkdir(parents=True, exist_ok=True)
        metrics = {"kind": name, "train": len(train), "split_sizes":
                   {"train": len(train), "dev": len(dev), "test": len(test)}}
        for split, frame in (("dev", dev), ("test", test), ("sick", load_processed("sick")),
                             ("paws", load_processed("paws"))):
            pred = model.predict(frame.s1.tolist(), frame.s2.tolist())
            result = frame.copy()
            result["pred"] = pred
            metrics[split] = {"forward": paws_metrics(frame.label, pred) if split == "paws"
                              else score_metrics(frame.score, pred)}
            if split == "test":
                metrics["test_filtered"] = {"forward": score_metrics(frame.score[clean_test], pred[clean_test])}
            result.to_csv(out / f"{split}.csv", index=False)
        if name == "tfidf_ridge":
            model.parser = None
            checkpoint = ROOT / "checkpoints" / "clean_retrain" / "tfidf_ridge.pkl"
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint.open("wb") as fh:
                pickle.dump(model, fh)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, nargs="+", default=[42, 13, 1234])
    parser.add_argument("--kind", choices=["bi", "cross"], nargs="+", default=["cross", "bi"])
    parser.add_argument("--lexical-only", action="store_true")
    args = parser.parse_args()
    if args.lexical_only:
        run_lexical()
        raise SystemExit(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    for seed in args.seed:
        for kind in args.kind:
            run(seed, kind, "cuda")
