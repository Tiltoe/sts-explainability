"""Tests for :mod:`src.preprocessing`."""

import pandas as pd
import pytest

from src.preprocessing import is_number, normalize_text, parse_esnli_marked, score_bin, subsample_train, tokenize


def test_normalize_collapses_whitespace_and_strips() -> None:
    assert normalize_text("  A   man \n plays\t") == "A man plays"


def test_normalize_quotes_and_nfkc() -> None:
    assert normalize_text("It’s “fine” Ａ") == 'It\'s "fine" A'


@pytest.mark.parametrize("value", [None, float("nan"), ""])
def test_normalize_empty_values(value: object) -> None:
    assert normalize_text(value) == ""


def test_tokenize_keeps_decimal_numbers_and_punct() -> None:
    assert tokenize("It costs 3.5 dollars, ok?") == ["It", "costs", "3.5", "dollars", ",", "ok", "?"]


def test_tokenize_contractions() -> None:
    assert tokenize("He doesn't run") == ["He", "doesn't", "run"]


@pytest.mark.parametrize(
    "tok,expected", [("12", True), ("1,000", True), ("three", True), ("Dozen", True), ("dog", False), ("3a", False)]
)
def test_is_number(tok: str, expected: bool) -> None:
    assert is_number(tok) is expected


def test_parse_esnli_marked() -> None:
    toks, mask = parse_esnli_marked("A *man* is *sleeping* .")
    assert toks == ["A", "man", "is", "sleeping", "."]
    assert mask == [0, 1, 0, 1, 0]


@pytest.mark.parametrize(
    "score,name", [(0.0, "[0,1)"), (0.99, "[0,1)"), (1.0, "[1,2)"), (3.5, "[3,4)"), (4.0, "[4,5]"), (5.0, "[4,5]")]
)
def test_score_bin(score: float, name: str) -> None:
    assert score_bin(score) == name


def test_subsample_train_fraction_and_determinism() -> None:
    df = pd.DataFrame({"s1": ["x"] * 1000, "s2": ["y"] * 1000, "score": [i % 50 / 10 for i in range(1000)]})
    a, b = subsample_train(df, 0.25, 1), subsample_train(df, 0.25, 1)
    assert abs(len(a) - 250) <= 5
    assert a.equals(b)
    assert len(subsample_train(df, 1.0, 1)) == 1000


def test_subsample_preserves_score_distribution() -> None:
    df = pd.DataFrame({"s1": ["x"] * 1000, "s2": ["y"] * 1000, "score": [i % 50 / 10 for i in range(1000)]})
    sub = subsample_train(df, 0.1, 0)
    assert abs(sub["score"].mean() - df["score"].mean()) < 0.15
