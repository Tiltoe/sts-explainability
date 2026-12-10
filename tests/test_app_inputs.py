"""Validation of user inputs for the Streamlit demo."""

import pytest

from src.inference import MAX_CHARS, validate_pair


def test_valid_pair_is_cleaned() -> None:
    v = validate_pair("  A man   plays. ", "A woman sings.")
    assert v.ok and v.s1 == "A man plays."


@pytest.mark.parametrize("s1,s2", [("", "ok"), ("ok", "   "), (None, "ok"), ("ok", None)])
def test_empty_inputs_rejected(s1: object, s2: object) -> None:
    v = validate_pair(s1, s2)
    assert not v.ok and "empty" in v.message


def test_too_long_input_rejected() -> None:
    v = validate_pair("word " * 200, "short")
    assert not v.ok and "too long" in v.message


def test_custom_max_chars() -> None:
    assert validate_pair("abcdef", "abc", max_chars=5).ok is False
    assert validate_pair("abcde", "abc", max_chars=5).ok is True


def test_punctuation_only_rejected() -> None:
    v = validate_pair("?!...", "A dog.")
    assert not v.ok and "no word" in v.message


def test_default_limit_constant() -> None:
    assert MAX_CHARS == 400
    assert validate_pair("a" * MAX_CHARS, "b").ok
