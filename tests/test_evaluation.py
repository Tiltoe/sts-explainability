"""Tests for metrics and significance tests."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    area_under_curve,
    auprc,
    breakdown,
    compare_systems,
    mean_std,
    mse,
    paired_bootstrap,
    paws_metrics,
    pearson,
    score_metrics,
    spearman,
    token_f1,
    top_k_mask,
    williams_test,
)


def test_correlations_perfect_and_constant() -> None:
    y = [0, 1, 2, 3, 4]
    assert pearson(y, y) == pytest.approx(1.0)
    assert spearman(y, [0, 1, 4, 9, 16]) == pytest.approx(1.0)
    assert pearson(y, [2, 2, 2, 2, 2]) == 0.0


def test_mse_and_score_metrics() -> None:
    assert mse([0, 0], [1, 3]) == pytest.approx(5.0)
    m = score_metrics([0, 1, 2], [0, 1, 2])
    assert m["pearson"] == pytest.approx(100) and m["mse"] == 0 and m["n"] == 3


def test_mean_std() -> None:
    m, s = mean_std([1.0, 2.0, 3.0])
    assert m == 2.0 and s == pytest.approx(1.0)
    assert mean_std([5.0]) == (5.0, 0.0)


def test_paired_bootstrap_identical_systems() -> None:
    rng = np.random.default_rng(0)
    y = rng.random(200)
    p = y + rng.normal(0, 0.1, 200)
    res = paired_bootstrap(y, p, p, n_boot=200)
    assert res["diff"] == 0 and res["diff_lo"] == 0 and res["diff_hi"] == 0


def test_paired_bootstrap_detects_better_system() -> None:
    rng = np.random.default_rng(1)
    y = rng.random(300)
    good, bad = y + rng.normal(0, 0.05, 300), y + rng.normal(0, 0.5, 300)
    res = paired_bootstrap(y, good, bad, n_boot=300)
    assert res["diff_lo"] > 0 and res["p_value"] < 0.05


def test_williams_equal_correlations_gives_zero() -> None:
    t, p = williams_test(0.8, 0.8, 0.9, 1000)
    assert t == pytest.approx(0.0) and p == pytest.approx(1.0)


def test_williams_sign_and_significance() -> None:
    t, p = williams_test(0.85, 0.80, 0.9, 1379)
    assert t > 0 and p < 0.001
    t2, _ = williams_test(0.80, 0.85, 0.9, 1379)
    assert t2 == pytest.approx(-t)


def test_compare_systems_keys() -> None:
    rng = np.random.default_rng(2)
    y = rng.random(100)
    res = compare_systems(y, y + rng.normal(0, 0.1, 100), y + rng.normal(0, 0.3, 100), n_boot=100)
    assert {"williams_p_pearson", "williams_p_spearman", "p_value"} <= set(res)


def test_paws_metrics() -> None:
    m = paws_metrics([0, 0, 1, 1], [1.0, 2.0, 3.0, 4.0])
    assert m["auc"] == 100 and m["acc@2.5"] == 100 and m["mean_pos"] == 3.5


def test_token_f1() -> None:
    assert token_f1([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert token_f1([1, 0, 0, 0], [0, 1, 0, 0]) == 0.0
    assert token_f1([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(2 / 3)
    assert token_f1([0, 0], [0, 0]) == 1.0


def test_auprc_perfect_and_undefined() -> None:
    assert auprc([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]) == pytest.approx(1.0)
    assert np.isnan(auprc([0, 0, 0], [0.1, 0.2, 0.3]))


def test_top_k_mask() -> None:
    np.testing.assert_array_equal(top_k_mask([0.1, 0.9, 0.5], 2), [0, 1, 1])
    assert top_k_mask([0.1, 0.2], 0).sum() == 0


def test_area_under_curve() -> None:
    assert area_under_curve([1, 1, 1]) == pytest.approx(1.0)
    assert area_under_curve([0, 1]) == pytest.approx(0.5)


def test_breakdown_by_genre_and_bin() -> None:
    df = pd.DataFrame(
        {"score": [0.5, 1.5, 4.5, 4.2], "pred": [0.7, 1.0, 4.0, 4.9], "genre": ["news", "news", "captions", "captions"]}
    )
    g = breakdown(df, by="genre")
    assert set(g.index) == {"news", "captions"}
    assert g.loc["news", "bias"] == pytest.approx((0.2 - 0.5) / 2)
    b = breakdown(df, by="bin")
    assert "[4,5]" in b.index and b.loc["[4,5]", "n"] == 2
