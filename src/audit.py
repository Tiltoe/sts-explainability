"""Diagnostics separate from the frozen experiment results."""
import argparse
import csv
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def normalise(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def pair_key(a, b):
    return tuple(sorted((normalise(a), normalise(b))))


def read_rows(split):
    with (ROOT / "data" / "processed" / f"stsb_{split}.csv").open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def matching_ids(left, right):
    keys = {pair_key(r["s1"], r["s2"]) for r in left}
    return [r["id"] for r in right if pair_key(r["s1"], r["s2"]) in keys]


def overlap(left, right):
    keys = {pair_key(r["s1"], r["s2"]) for r in left}
    return sum(pair_key(r["s1"], r["s2"]) in keys for r in right)


def split_audit():
    train, dev, test = (read_rows(s) for s in ("train", "dev", "test"))
    return {
        "train_dev_matches": overlap(train, dev),
        "train_test_matches": overlap(train, test),
        "dev_test_matches": overlap(dev, test),
        "note": "Counts evaluation rows with an exact normalized pair in the earlier split, including reversals. Not a pretraining audit.",
    }


def filtered_scores():
    from scipy.stats import spearmanr
    train, dev, test = (read_rows(s) for s in ("train", "dev", "test"))
    excluded = set(matching_ids(train, test) + matching_ids(dev, test))
    results = []
    for path in sorted((ROOT / "results" / "predictions").glob("*__test.csv")):
        with path.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        clean = [r for r in rows if r["id"] not in excluded]
        def rho(items):
            return 100 * float(spearmanr([float(r["score"]) for r in items],
                                         [float(r["pred"]) for r in items]).statistic)
        results.append({"model": path.stem.removesuffix("__test"), "n": len(rows),
                        "clean": len(clean), "original": rho(rows), "filtered": rho(clean)})
    return results


def symmetry_audit():
    import numpy as np
    from src.inference import Predictor
    model = Predictor("DeBERTa-v3-small (cross-encoder)")
    rows = read_rows("dev")
    a, b = ([r[c] for r in rows] for c in ("s1", "s2"))
    gaps = np.abs(model.predict(a, b) - model.predict(b, a))
    return {"n": len(gaps), "mean_abs_gap": float(gaps.mean()),
            "max_abs_gap": float(gaps.max()), "share_above_0_5": float((gaps > .5).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symmetry", action="store_true")
    parser.add_argument("--filtered-scores", action="store_true")
    args = parser.parse_args()
    print(json.dumps(split_audit(), indent=2))
    if args.filtered_scores:
        print(json.dumps(filtered_scores(), indent=2))
    if args.symmetry:
        print(json.dumps(symmetry_audit(), indent=2))


if __name__ == "__main__":
    main()
