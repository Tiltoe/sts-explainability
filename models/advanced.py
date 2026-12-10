"""Neural STS models written directly on top of ``transformers`` + PyTorch.

* :class:`BiEncoder` (models 3-4): a shared Transformer encodes each sentence,
  token states are pooled (mean / CLS / max) and the cosine of the two
  sentence vectors is the similarity. Trained with the cosine-similarity
  regression objective of Reimers & Gurevych (2019): ``MSE(cos, gold / 5)``.
* :class:`CrossEncoder` (model 5): both sentences are fed jointly
  (``[CLS] s1 [SEP] s2 [SEP]``), a linear head on the first token produces a
  logit and ``5 * sigmoid(logit)`` is the score. Trained with BCE-with-logits
  on ``gold / 5``.

No ``sentence_transformers.fit`` is used; the training loop lives in
:mod:`src.training`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

POOLINGS = ("mean", "cls", "max")


def pool(hidden: torch.Tensor, mask: torch.Tensor, mode: str) -> torch.Tensor:
    """Pool token states into a sentence vector.

    Args:
        hidden: ``(batch, seq, dim)`` last hidden states.
        mask: ``(batch, seq)`` attention mask (1 = real token).
        mode: ``"mean"``, ``"cls"`` or ``"max"``.

    Returns:
        ``(batch, dim)`` pooled representation.
    """
    if mode == "cls":
        return hidden[:, 0]
    m = mask.unsqueeze(-1).to(hidden.dtype)
    if mode == "mean":
        return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
    if mode == "max":
        return hidden.masked_fill(m == 0, torch.finfo(hidden.dtype).min).max(1).values
    raise ValueError(f"Unknown pooling {mode!r}; choose from {POOLINGS}")


def count_parameters(module: nn.Module) -> int:
    """Return the number of parameters of a module."""
    return sum(p.numel() for p in module.parameters())


class BiEncoder(nn.Module):
    """Siamese Transformer encoder with configurable pooling."""

    def __init__(
        self,
        model_name: str | None = None,
        pooling: str = "mean",
        max_len: int = 128,
        backbone: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
    ) -> None:
        """Build from a Hub name, or from an explicit backbone/tokenizer (tests).

        Args:
            model_name: Hugging Face model id or local directory.
            pooling: One of :data:`POOLINGS`.
            max_len: Truncation length in sub-word tokens.
            backbone: Optional pre-built ``AutoModel``-like module.
            tokenizer: Optional tokenizer matching ``backbone``.
        """
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"Unknown pooling {pooling!r}")
        self.model_name = model_name
        self.pooling = pooling
        self.max_len = max_len
        self.backbone = backbone if backbone is not None else AutoModel.from_pretrained(model_name, dtype=torch.float32)
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(model_name)

    @property
    def device(self) -> torch.device:
        """Device of the backbone parameters."""
        return next(self.parameters()).device

    def tokenize(self, texts: Sequence[str]) -> dict[str, torch.Tensor]:
        """Tokenise a batch of single sentences on the model device."""
        enc = self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def encode_batch(self, enc: dict[str, torch.Tensor]) -> torch.Tensor:
        """Pooled sentence vectors for an already tokenised batch."""
        out = self.backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        return pool(out.last_hidden_state, enc["attention_mask"], self.pooling)

    def forward(self, s1: Sequence[str], s2: Sequence[str]) -> torch.Tensor:
        """Cosine similarity between pooled vectors of the two sentence lists."""
        e1 = self.encode_batch(self.tokenize(s1))
        e2 = self.encode_batch(self.tokenize(s2))
        return nn.functional.cosine_similarity(e1, e2, dim=-1)

    @torch.no_grad()
    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Embed sentences (no gradient), returned as a numpy array."""
        self.eval()
        vecs = [
            self.encode_batch(self.tokenize(texts[i : i + batch_size])).float().cpu()
            for i in range(0, len(texts), batch_size)
        ]
        return torch.cat(vecs).numpy() if vecs else np.zeros((0, 0))

    @torch.no_grad()
    def predict(
        self, s1: Sequence[str], s2: Sequence[str], batch_size: int = 64, device: str | None = None
    ) -> np.ndarray:
        """STS scores in [0, 5] (``clip(5 * cos)``)."""
        if device is not None:
            self.to(device)
        self.eval()
        out = []
        for i in range(0, len(s1), batch_size):
            out.append(self.forward(s1[i : i + batch_size], s2[i : i + batch_size]).float().cpu())
        cos = torch.cat(out).numpy() if out else np.zeros(0)
        return np.clip(cos * 5.0, 0.0, 5.0)

    @torch.no_grad()
    def token_embeddings(self, text: str) -> tuple[list[str], np.ndarray]:
        """Contextual embeddings of each sub-word (special tokens removed).

        Returns:
            ``(tokens, matrix)`` with ``matrix`` of shape ``(n_tokens, dim)``.
        """
        self.eval()
        enc = self.tokenize([text])
        hidden = self.backbone(**{k: enc[k] for k in ("input_ids", "attention_mask")}).last_hidden_state[0]
        ids = enc["input_ids"][0].tolist()
        special = set(self.tokenizer.all_special_ids)
        keep = [i for i, t in enumerate(ids) if t not in special]
        toks = self.tokenizer.convert_ids_to_tokens([ids[i] for i in keep])
        return toks, hidden[keep].float().cpu().numpy()

    def save(self, path: str | Path) -> None:
        """Save backbone, tokenizer and pooling config to a directory."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "sts_config.json").write_text(json.dumps({"pooling": self.pooling, "max_len": self.max_len}))

    @classmethod
    def load(cls, path: str | Path) -> BiEncoder:
        """Load a model saved with :meth:`save`."""
        cfg = json.loads((Path(path) / "sts_config.json").read_text())
        return cls(str(path), pooling=cfg["pooling"], max_len=cfg["max_len"])


class CrossEncoder(nn.Module):
    """Joint-encoding regressor: ``5 * sigmoid(w . h_[CLS] + b)``."""

    def __init__(
        self,
        model_name: str | None = None,
        max_len: int = 128,
        dropout: float = 0.1,
        backbone: PreTrainedModel | None = None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        attn_implementation: str = "eager",
    ) -> None:
        """Build from a Hub name, or from an explicit backbone/tokenizer (tests).

        Eager attention is used so that attention weights can be returned.
        """
        super().__init__()
        self.model_name = model_name
        self.max_len = max_len
        self.backbone = (
            backbone
            if backbone is not None
            else AutoModel.from_pretrained(model_name, attn_implementation=attn_implementation, dtype=torch.float32)
        )
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(model_name)
        hidden = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    @property
    def device(self) -> torch.device:
        """Device of the parameters."""
        return next(self.parameters()).device

    def tokenize(self, s1: Sequence[str], s2: Sequence[str]) -> dict[str, torch.Tensor]:
        """Tokenise sentence pairs on the model device."""
        enc = self.tokenizer(
            list(s1), list(s2), padding=True, truncation=True, max_length=self.max_len, return_tensors="pt"
        )
        return {k: v.to(self.device) for k, v in enc.items()}

    def logits_from_embeds(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor, tuple | None]:
        """Forward from input embeddings (used by Integrated Gradients)."""
        kwargs = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "output_attentions": output_attentions,
        }
        if token_type_ids is not None and self.backbone.config.type_vocab_size > 1:
            kwargs["token_type_ids"] = token_type_ids
        out = self.backbone(**kwargs)
        cls = self.dropout(out.last_hidden_state[:, 0])
        return self.head(cls).squeeze(-1), (out.attentions if output_attentions else None)

    def forward_encoded(
        self, enc: dict[str, torch.Tensor], output_attentions: bool = False
    ) -> tuple[torch.Tensor, tuple | None]:
        """Logits (and optionally attentions) for a tokenised batch."""
        embeds = self.backbone.get_input_embeddings()(enc["input_ids"])
        return self.logits_from_embeds(embeds, enc["attention_mask"], enc.get("token_type_ids"), output_attentions)

    def forward(self, s1: Sequence[str], s2: Sequence[str]) -> torch.Tensor:
        """Raw logits for a batch of pairs."""
        return self.forward_encoded(self.tokenize(s1, s2))[0]

    @torch.no_grad()
    def predict(
        self, s1: Sequence[str], s2: Sequence[str], batch_size: int = 64, device: str | None = None
    ) -> np.ndarray:
        """STS scores in [0, 5]."""
        if device is not None:
            self.to(device)
        self.eval()
        out = [
            torch.sigmoid(self.forward(s1[i : i + batch_size], s2[i : i + batch_size])).float().cpu()
            for i in range(0, len(s1), batch_size)
        ]
        return (torch.cat(out).numpy() * 5.0) if out else np.zeros(0)

    def save(self, path: str | Path) -> None:
        """Save backbone, tokenizer and regression head."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        torch.save(self.head.state_dict(), path / "head.pt")
        (path / "sts_config.json").write_text(json.dumps({"max_len": self.max_len}))

    @classmethod
    def load(cls, path: str | Path) -> CrossEncoder:
        """Load a model saved with :meth:`save`."""
        cfg = json.loads((Path(path) / "sts_config.json").read_text())
        model = cls(str(path), max_len=cfg["max_len"])
        model.head.load_state_dict(torch.load(Path(path) / "head.pt", map_location="cpu"))
        return model
