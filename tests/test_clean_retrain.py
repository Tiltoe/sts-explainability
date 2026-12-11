import numpy as np
import pandas as pd
import pytest

from src.clean_retrain import clean_splits, keys
from src.inference import symmetric_predict


def test_clean_splits_keep_test_and_remove_reversed_duplicates():
    train = pd.DataFrame({"s1": ["A", "C", "E"], "s2": ["B", "D", "F"]})
    dev = pd.DataFrame({"s1": [" b ", "G"], "s2": ["a", "H"]})
    test = pd.DataFrame({"s1": ["D", "H"], "s2": ["C", "G"]})
    tr, de, te = clean_splits(train, dev, test)
    assert keys(tr) == [("e", "f")]
    assert keys(de) == [("a", "b")]
    pd.testing.assert_frame_equal(te, test)


def test_symmetry_exact_and_average():
    def directional(a, b):
        return np.array([len(x) / 10 for x in a])
    a, b = ["abcd", "a"], ["a", "abc"]
    np.testing.assert_allclose(symmetric_predict(directional, a, b), [.25, .2])
    np.testing.assert_array_equal(symmetric_predict(directional, a, b), symmetric_predict(directional, b, a))
    with pytest.raises(ValueError):
        symmetric_predict(directional, a, b[:1])


def test_symmetric_ig_remaps_positions(monkeypatch):
    from src import explain
    def fake(model, a, b, **kwargs):
        assert kwargs["score_target"]
        return np.arange(len(a)), np.arange(len(b)) + 2, .1
    monkeypatch.setattr(explain, "integrated_gradients", fake)
    a, b, delta = explain.symmetric_integrated_gradients(None, ["a", "b"], ["c"])
    np.testing.assert_array_equal(a, [1, 2])
    np.testing.assert_array_equal(b, [1])
    assert delta == .1
