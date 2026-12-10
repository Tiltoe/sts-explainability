"""Non-neural and zero-shot baselines (models 1-3 of the baseline ladder).

1. :class:`JaccardBaseline` - lemma Jaccard, no training.
2. :class:`TfidfCosineBaseline` and :class:`TfidfRidgeBaseline` - TF-IDF cosine,
   then Ridge regression over hand-crafted features.
3. :class:`ZeroShotBiEncoder` - pre-trained ``all-MiniLM-L6-v2``, cosine x 5.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from models.utils import rescale_cosine
from src.preprocessing import is_number, normalize_text

FEATURE_NAMES = ["tfidf_cos", "lemma_jaccard", "len_diff", "noun_overlap", "num_overlap"]


@dataclass
class ParsedSentence:
    """Linguistic view of a sentence needed by the feature-based baselines."""

    lemmas: list[str]
    nouns: set[str] = field(default_factory=set)
    numbers: set[str] = field(default_factory=set)


def jaccard(a: Iterable[str], b: Iterable[str], empty: float = 1.0) -> float:
    """Jaccard index of two token collections.

    Args:
        a: First collection.
        b: Second collection.
        empty: Value returned when both are empty.

    Returns:
        ``|A & B| / |A | B|``.
    """
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return empty
    return len(sa & sb) / len(sa | sb)


class SentenceParser:
    """spaCy-backed parser with an in-memory cache (sentences repeat a lot)."""

    def __init__(self, nlp=None) -> None:  # noqa: ANN001
        """Create the parser; ``nlp`` defaults to ``en_core_web_sm``."""
        if nlp is None:
            from src.preprocessing import get_nlp

            nlp = get_nlp()
        self.nlp = nlp
        self.cache: dict[str, ParsedSentence] = {}

    def parse_many(self, texts: Sequence[str]) -> list[ParsedSentence]:
        """Parse a list of sentences, re-using cached analyses."""
        todo = list({normalize_text(t) for t in texts} - set(self.cache))
        for text, doc in zip(todo, self.nlp.pipe(todo, batch_size=256)):
            toks = [t for t in doc if not (t.is_punct or t.is_space)]
            self.cache[text] = ParsedSentence(
                lemmas=[t.lemma_.lower() for t in toks],
                nouns={t.lemma_.lower() for t in toks if t.pos_ in ("NOUN", "PROPN")},
                numbers={t.text.lower() for t in toks if t.like_num or is_number(t.text)},
            )
        return [self.cache[normalize_text(t)] for t in texts]


class JaccardBaseline:
    """Model 1: ``5 * Jaccard(lemmas(s1), lemmas(s2))`` - no training."""

    def __init__(self, parser: SentenceParser | None = None) -> None:
        """Create the baseline with an optional shared parser."""
        self.parser = parser or SentenceParser()

    def predict(self, s1: Sequence[str], s2: Sequence[str]) -> np.ndarray:
        """Predict STS scores in [0, 5]."""
        p1, p2 = self.parser.parse_many(s1), self.parser.parse_many(s2)
        return np.array([5.0 * jaccard(a.lemmas, b.lemmas) for a, b in zip(p1, p2)])


class TfidfCosineBaseline:
    """Model 2a: cosine between TF-IDF vectors (unigrams+bigrams), x 5."""

    def __init__(self) -> None:
        """Create an unfitted vectoriser."""
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)

    def fit(self, corpus: Sequence[str]) -> TfidfCosineBaseline:
        """Fit the IDF statistics on training sentences."""
        self.vec.fit([normalize_text(t) for t in corpus])
        return self

    def cosine(self, s1: Sequence[str], s2: Sequence[str]) -> np.ndarray:
        """Row-wise cosine of the (L2-normalised) TF-IDF vectors."""
        a = self.vec.transform([normalize_text(t) for t in s1])
        b = self.vec.transform([normalize_text(t) for t in s2])
        return np.asarray(a.multiply(b).sum(axis=1)).ravel()

    def predict(self, s1: Sequence[str], s2: Sequence[str]) -> np.ndarray:
        """Predict STS scores in [0, 5]."""
        return rescale_cosine(self.cosine(s1, s2))


class TfidfRidgeBaseline:
    """Model 2b: Ridge regression on five interpretable pair features."""

    def __init__(self, alpha: float = 1.0, parser: SentenceParser | None = None) -> None:
        """Create the model with Ridge regularisation ``alpha``."""
        self.alpha = alpha
        self.parser = parser or SentenceParser()
        self.tfidf = TfidfCosineBaseline()
        self.scaler = StandardScaler()
        self.ridge = Ridge(alpha=alpha)

    def features(self, s1: Sequence[str], s2: Sequence[str]) -> np.ndarray:
        """Compute the ``(n, 5)`` feature matrix (see ``FEATURE_NAMES``)."""
        if self.parser is None:  # after unpickling
            self.parser = SentenceParser()
        cos = self.tfidf.cosine(s1, s2)
        p1, p2 = self.parser.parse_many(s1), self.parser.parse_many(s2)
        rows = []
        for c, a, b in zip(cos, p1, p2):
            la, lb = len(a.lemmas), len(b.lemmas)
            rows.append(
                [
                    c,
                    jaccard(a.lemmas, b.lemmas),
                    abs(la - lb) / max(la, lb, 1),
                    jaccard(a.nouns, b.nouns),
                    jaccard(a.numbers, b.numbers),
                ]
            )
        return np.asarray(rows, dtype=float)

    def fit(self, s1: Sequence[str], s2: Sequence[str], y: Sequence[float]) -> TfidfRidgeBaseline:
        """Fit TF-IDF on the training sentences, then the scaled Ridge."""
        self.tfidf.fit(list(s1) + list(s2))
        x = self.scaler.fit_transform(self.features(s1, s2))
        self.ridge.fit(x, np.asarray(y, dtype=float))
        return self

    def predict(self, s1: Sequence[str], s2: Sequence[str]) -> np.ndarray:
        """Predict STS scores clipped to [0, 5]."""
        x = self.scaler.transform(self.features(s1, s2))
        return np.clip(self.ridge.predict(x), 0.0, 5.0)

    def coefficients(self) -> dict[str, float]:
        """Standardised Ridge coefficients, a global explanation of model 2b."""
        return dict(zip(FEATURE_NAMES, self.ridge.coef_.tolist()))


class ZeroShotBiEncoder:
    """Model 3: pre-trained sentence encoder, cosine rescaled to [0, 5].

    Uses our own :class:`models.advanced.BiEncoder` wrapper (mean pooling) so the
    zero-shot and fine-tuned variants share exactly the same code path.
    """

    def __init__(
        self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu", pooling: str = "mean"
    ) -> None:
        """Load the pre-trained encoder without any fine-tuning."""
        from models.advanced import BiEncoder

        self.model = BiEncoder(model_name, pooling=pooling).to(device)
        self.device = device

    def predict(self, s1: Sequence[str], s2: Sequence[str], batch_size: int = 64) -> np.ndarray:
        """Predict STS scores in [0, 5]."""
        return self.model.predict(list(s1), list(s2), batch_size=batch_size, device=self.device)
