"""Download every dataset used in the project into ``data/raw``.

Sources (all public):

* STS Benchmark (Cer et al., 2017) - Hugging Face mirror ``mteb/stsbenchmark-sts``
  which keeps the official train/dev/test splits *and* the genre column
  (the original ixa2.si.ehu.eus tarball returns HTTP 403 at the time of writing).
* SICK-R (Marelli et al., 2014) - ``mteb/sickr-sts`` (test portion, 9,927 pairs).
* PAWS-Wiki labeled_final (Zhang et al., 2019) - ``google-research-datasets/paws``.
* e-SNLI (Camburu et al., 2018) - official CSV with human highlight rationales,
  from https://github.com/OanaMariaCamburu/e-SNLI.

Usage::

    python data/scripts/download.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "raw"
ESNLI_URL = "https://raw.githubusercontent.com/OanaMariaCamburu/e-SNLI/master/dataset/esnli_test.csv"


def download_hf(name: str, config: str | None, out_prefix: str) -> None:
    """Download all splits of a Hugging Face dataset into CSV files.

    Args:
        name: Hub identifier of the dataset.
        config: Optional configuration name.
        out_prefix: File prefix in ``data/raw``.
    """
    from datasets import load_dataset

    ds = load_dataset(name, config) if config else load_dataset(name)
    for split, part in ds.items():
        out = RAW / f"{out_prefix}_{split}.csv"
        part.to_pandas().to_csv(out, index=False)
        print(f"  wrote {out.name}: {len(part)} rows")


def download_url(url: str, out: Path) -> None:
    """Download a single file over HTTPS if it does not exist yet."""
    if out.exists():
        print(f"  {out.name} already present")
        return
    urllib.request.urlretrieve(url, out)  # noqa: S310 - fixed, trusted URL
    print(f"  wrote {out.name}")


def main() -> int:
    """Entry point."""
    RAW.mkdir(parents=True, exist_ok=True)
    print("STS-B ...")
    download_hf("mteb/stsbenchmark-sts", None, "stsb")
    print("SICK-R ...")
    download_hf("mteb/sickr-sts", None, "sickr")
    print("PAWS ...")
    download_hf("google-research-datasets/paws", "labeled_final", "paws")
    print("e-SNLI ...")
    download_url(ESNLI_URL, RAW / "esnli_test.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
