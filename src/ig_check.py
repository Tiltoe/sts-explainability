"""Completeness check of Integrated Gradients on the fine-tuned cross-encoder.

``python -m src.ig_check`` writes ``results/ig_completeness.json``: the
completeness error ``|sum(attr) - (f(x) - f(x'))| / |f(x) - f(x')|`` on dev
pairs, with a fixed number of steps and with the adaptive schedule used in
:func:`src.explain.integrated_gradients`.
"""

from __future__ import annotations

import numpy as np
import torch

from models.utils import ROOT, get_device, save_json, set_seed
from src.explain import _pair_encoding, integrated_gradients, load_final_models
from src.preprocessing import load_processed, tokenize

N_PAIRS = 50


def _gap(ce, w1: list[str], w2: list[str]) -> float:  # noqa: ANN001
    """|f(x) - f(x')| for the [PAD] baseline (logit units)."""
    enc, mapping = _pair_encoding(ce, w1, w2)
    ids = enc["input_ids"]
    special = torch.tensor([[s is None for s, _ in mapping]], device=ids.device)
    base = torch.where(special, ids, torch.full_like(ids, ce.tokenizer.pad_token_id))
    emb = ce.backbone.get_input_embeddings()
    with torch.no_grad():
        fx = ce.logits_from_embeds(emb(ids), enc["attention_mask"], enc.get("token_type_ids"))[0]
        fb = ce.logits_from_embeds(emb(base), enc["attention_mask"], enc.get("token_type_ids"))[0]
    return abs(float(fx[0] - fb[0]))


def main() -> None:
    """Run the check and save the summary."""
    set_seed(0)
    _, ce = load_final_models(get_device())
    ce.eval()
    dev = load_processed("stsb_dev").sample(N_PAIRS, random_state=0)
    rel: dict[str, list[float]] = {"fixed_32": [], "fixed_64": [], "adaptive": []}
    for _, r in dev.iterrows():
        w1, w2 = tokenize(r.s1), tokenize(r.s2)
        gap = max(_gap(ce, w1, w2), 1e-6)
        for name, kw in [("fixed_32", {"steps": 32, "max_steps": 32}), ("fixed_64", {"steps": 64, "max_steps": 64}),
                         ("adaptive", {"steps": 32})]:
            *_, delta = integrated_gradients(ce, w1, w2, **kw)
            rel[name].append(delta / gap)
    out: dict[str, float | int] = {"n_pairs": N_PAIRS}
    for name, v in rel.items():
        a = np.array(v)
        out[f"{name}_median_rel_err"] = float(np.median(a))
        out[f"{name}_max_rel_err"] = float(a.max())
        out[f"{name}_share_above_5pct"] = float((a > 0.05).mean())
    save_json(out, ROOT / "results" / "ig_completeness.json")
    print(out)


if __name__ == "__main__":
    main()
