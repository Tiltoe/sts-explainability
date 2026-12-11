"""Inference helpers shared by the Streamlit demo and the CLI.

``python -m src.inference "A man plays guitar." "A person plays an instrument."``
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from models.utils import ROOT
from src.preprocessing import normalize_text

CKPT = ROOT / "checkpoints"
MAX_CHARS = 400
ZERO_SHOT = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class ValidationResult:
    """Outcome of :func:`validate_pair`."""

    ok: bool
    message: str
    s1: str
    s2: str


def validate_pair(s1: Any, s2: Any, max_chars: int = MAX_CHARS) -> ValidationResult:
    """Check and clean a user-provided sentence pair.

    Rules: both sentences must be non-empty after normalisation, contain at
    least one alphanumeric character and be at most ``max_chars`` characters.

    Args:
        s1: First sentence (any type; ``None`` counts as empty).
        s2: Second sentence.
        max_chars: Maximum allowed length per sentence.

    Returns:
        A :class:`ValidationResult` with the cleaned sentences.
    """
    a = normalize_text("" if s1 is None else s1)
    b = normalize_text("" if s2 is None else s2)
    for name, s in (("Sentence 1", a), ("Sentence 2", b)):
        if not s:
            return ValidationResult(False, f"{name} is empty.", a, b)
        if not any(c.isalnum() for c in s):
            return ValidationResult(False, f"{name} contains no word.", a, b)
        if len(s) > max_chars:
            return ValidationResult(False, f"{name} is too long ({len(s)} > {max_chars} characters).", a, b)
    return ValidationResult(True, "ok", a, b)


def find_checkpoint(kind: str, seed: int = 42) -> Path | None:
    """Return the final checkpoint directory of a model kind, if present."""
    env = os.environ.get(f"STS_{kind.upper()}_CKPT")
    if env and Path(env).exists():
        return Path(env)
    pattern = {"bi": f"final__bi_mean_*_seed{seed}", "cross": f"final__cross_*_seed{seed}"}[kind]
    found = sorted(CKPT.glob(pattern))
    if found:
        return found[0]
    clean = CKPT / "clean_retrain" / f"{kind}_seed{seed}"
    return clean if (clean / "sts_config.json").is_file() else None


def find_ridge():
    for path in (CKPT / "tfidf_ridge.pkl", CKPT / "clean_retrain" / "tfidf_ridge.pkl"):
        if path.is_file():
            return path
    return None


def symmetric_predict(predict, s1, s2):
    """Average the two directional predictions on the STS score scale."""
    if len(s1) != len(s2):
        raise ValueError("Sentence lists must have equal length.")
    a, b = list(s1), list(s2)
    forward = np.asarray(predict(a, b), dtype=float)
    reverse = np.asarray(predict(b, a), dtype=float)
    return (forward + reverse) / 2


def dir_size_mb(path: Path | None) -> float:
    """Total size of the files in a directory, in MB."""
    if path is None or not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


class Predictor:
    """Uniform ``predict(s1_list, s2_list)`` over every model of the ladder."""

    NAMES = (
        "Jaccard (lemmas)",
        "TF-IDF + Ridge",
        "MiniLM zero-shot",
        "MiniLM fine-tuned (bi-encoder)",
        "DeBERTa-v3-small (cross-encoder)",
    )

    def __init__(self, name: str, device: str = "cpu") -> None:
        """Load the model called ``name`` (one of :attr:`NAMES`)."""
        self.name = name
        self.device = device
        self.size_mb = 0.0
        self.n_params = 0
        self.bi = None
        t0 = time.time()
        if name == "Jaccard (lemmas)":
            from models.baseline import JaccardBaseline

            self.model = JaccardBaseline()
        elif name == "TF-IDF + Ridge":
            path = find_ridge()
            if path is None:
                raise FileNotFoundError("Run `make train` to create checkpoints/tfidf_ridge.pkl")
            with open(path, "rb") as fh:
                self.model = pickle.load(fh)  # noqa: S301 - our own artefact
            self.size_mb = path.stat().st_size / 1e6
        elif name in ("MiniLM zero-shot", "MiniLM fine-tuned (bi-encoder)"):
            from models.advanced import BiEncoder, count_parameters

            ck = find_checkpoint("bi") if "fine-tuned" in name else None
            if "fine-tuned" in name and ck is None:
                raise FileNotFoundError("Fine-tuned bi-encoder checkpoint not found.")
            self.model = (BiEncoder.load(ck) if ck else BiEncoder(ZERO_SHOT)).to(device)
            self.bi = self.model
            self.n_params = count_parameters(self.model)
            self.size_mb = dir_size_mb(ck) if ck else self.n_params * 4 / 1e6
        elif name == "DeBERTa-v3-small (cross-encoder)":
            from models.advanced import CrossEncoder, count_parameters

            ck = find_checkpoint("cross")
            if ck is None:
                raise FileNotFoundError("Cross-encoder checkpoint not found.")
            self.model = CrossEncoder.load(ck).to(device)
            self.n_params = count_parameters(self.model)
            self.size_mb = dir_size_mb(ck)
        else:
            raise ValueError(f"Unknown model {name!r}")
        self.load_time = time.time() - t0

    def predict_directional(self, s1: list[str], s2: list[str]) -> np.ndarray:
        """Scores in [0, 5]."""
        return np.asarray(self.model.predict(list(s1), list(s2)), dtype=float)

    def predict(self, s1: list[str], s2: list[str]) -> np.ndarray:
        """Scores in [0, 5]; the cross-encoder is symmetric at inference time."""
        if self.name == "DeBERTa-v3-small (cross-encoder)":
            return symmetric_predict(self.predict_directional, s1, s2)
        return self.predict_directional(s1, s2)

    def timed_predict(self, s1: str, s2: str) -> tuple[float, float]:
        """Score one pair and return ``(score, milliseconds)``."""
        t0 = time.perf_counter()
        score = float(self.predict([s1], [s2])[0])
        return score, 1000 * (time.perf_counter() - t0)


def main() -> None:
    """Score one pair from the command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("s1")
    ap.add_argument("s2")
    ap.add_argument("--model", default="MiniLM zero-shot", choices=Predictor.NAMES)
    args = ap.parse_args()
    v = validate_pair(args.s1, args.s2)
    if not v.ok:
        raise SystemExit(v.message)
    p = Predictor(args.model)
    score, ms = p.timed_predict(v.s1, v.s2)
    print(f"{args.model}: {score:.2f} / 5  ({ms:.0f} ms)")


if __name__ == "__main__":
    main()
