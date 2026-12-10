"""Shared fixtures: tiny, randomly initialised Transformer models built offline."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

WORDS = (
    "a the man woman dog cat is are plays playing guitar piano not no two three "
    "four big small red blue car runs running eats food in on of and . , ? ! "
    "people person child children sits sitting"
).split()


@pytest.fixture(scope="session")
def tiny_tokenizer():  # noqa: ANN201
    """A BERT WordPiece tokenizer over a ~45-word vocabulary (no download)."""
    from transformers import BertTokenizerFast

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS + ["##s", "##ing"]
    tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    assert tok.vocab_size == len(vocab)
    return tok


def _tiny_bert(tok, seed: int = 0):  # noqa: ANN001, ANN202
    import torch
    from transformers import BertConfig, BertModel

    torch.manual_seed(seed)
    cfg = BertConfig(
        vocab_size=tok.vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        attn_implementation="eager",
    )
    return BertModel(cfg)


@pytest.fixture()
def tiny_bi(tiny_tokenizer):  # noqa: ANN001, ANN201
    """Randomly initialised :class:`BiEncoder`."""
    from models.advanced import BiEncoder

    return BiEncoder(backbone=_tiny_bert(tiny_tokenizer), tokenizer=tiny_tokenizer, max_len=32)


@pytest.fixture()
def tiny_cross(tiny_tokenizer):  # noqa: ANN001, ANN201
    """Randomly initialised :class:`CrossEncoder`."""
    import torch

    from models.advanced import CrossEncoder

    torch.manual_seed(0)
    return CrossEncoder(backbone=_tiny_bert(tiny_tokenizer, 1), tokenizer=tiny_tokenizer, max_len=32)
