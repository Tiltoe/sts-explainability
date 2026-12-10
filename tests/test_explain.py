"""Tests for alignment, attributions and faithfulness metrics."""

import numpy as np
import pytest
import torch

from src.explain import (
    align_pair,
    cosine_matrix,
    faithfulness,
    greedy_align,
    hungarian_align,
    integrated_gradients,
    label_units,
    occlusion,
    plausibility,
    word_embeddings,
)


def test_cosine_matrix_values() -> None:
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    np.testing.assert_allclose(cosine_matrix(a, a), np.eye(2), atol=1e-7)


def test_greedy_and_hungarian_differ_on_trap_matrix() -> None:
    # Greedy grabs 0.9 first and is forced into 0.0; optimum is 0.8 + 0.8.
    sim = np.array([[0.9, 0.8], [0.8, 0.0]])
    assert greedy_align(sim) == [(0, 0), (1, 1)]
    assert hungarian_align(sim) == [(0, 1), (1, 0)]
    g = sum(sim[i, j] for i, j in greedy_align(sim))
    h = sum(sim[i, j] for i, j in hungarian_align(sim))
    assert h >= g


@pytest.mark.parametrize("aligner", [greedy_align, hungarian_align])
def test_alignment_is_one_to_one(aligner) -> None:  # noqa: ANN001
    sim = np.random.default_rng(0).random((5, 3))
    pairs = aligner(sim)
    assert len(pairs) == 3
    assert len({i for i, _ in pairs}) == 3 and len({j for _, j in pairs}) == 3


def test_alignment_empty_matrix() -> None:
    assert greedy_align(np.zeros((0, 3))) == [] and hungarian_align(np.zeros((0, 3))) == []


def test_label_units_thresholds() -> None:
    sim = np.array([[0.9, 0.0], [0.0, 0.5], [0.1, 0.2]])
    pairs = [(0, 0), (1, 1)]
    labels, sims, match = label_units(3, pairs, sim, 0, hi=0.7, lo=0.45)
    assert labels == ["aligned", "partial", "unaligned"]
    assert match == [0, 1, -1] and sims[0] == pytest.approx(0.9)
    labels2, _, _ = label_units(2, pairs, sim, 1, hi=0.7, lo=0.45)
    assert labels2 == ["aligned", "partial"]


def test_word_embeddings_one_row_per_word(tiny_bi) -> None:  # noqa: ANN001
    emb = word_embeddings(tiny_bi, ["a", "man", "playing", "guitar"])
    assert emb.shape == (4, 32)


def test_align_pair_identical_sentence_is_fully_aligned(tiny_bi) -> None:  # noqa: ANN001
    exp = align_pair(tiny_bi, "a man plays guitar", "a man plays guitar", chunks=False)
    assert exp.labels1 == ["aligned"] * 4
    assert exp.score == pytest.approx(5.0, abs=1e-3)
    assert exp.word_score() == pytest.approx(1.0, abs=1e-5)


def test_occlusion_with_toy_model() -> None:
    def predict(a: list[str], b: list[str]) -> np.ndarray:
        return np.array([float("dog" in x) + float("dog" in y) for x, y in zip(a, b)])

    o1, o2, full = occlusion(predict, ["a", "dog"], ["the", "dog", "runs"])
    assert full == 2.0
    np.testing.assert_allclose(o1, [0, 1])
    np.testing.assert_allclose(o2, [0, 1, 0])


def test_faithfulness_rewards_correct_importance() -> None:
    def predict(a: list[str], b: list[str]) -> np.ndarray:
        return np.array([5.0 * ("not" in x.split()) for x in a])

    w1, w2 = ["he", "is", "not", "here", "now"], ["he", "is", "here"]
    good = np.array([0, 0, 1.0, 0, 0, 0, 0, 0])
    bad = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])
    fg = faithfulness(predict, w1, w2, good, [0.1, 0.2])
    fb = faithfulness(predict, w1, w2, bad, [0.1, 0.2])
    assert fg["comprehensiveness"] > fb["comprehensiveness"]
    assert fg["sufficiency"] < fb["sufficiency"]
    assert fg["deletion_auc"] >= fb["deletion_auc"]


def test_plausibility_metrics() -> None:
    res = plausibility(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.8, 0.2]), k=2)
    assert res["token_f1"] == 1.0 and res["auprc"] == pytest.approx(1.0)


def test_integrated_gradients_completeness(tiny_cross) -> None:  # noqa: ANN001
    a1, a2, delta = integrated_gradients(tiny_cross, ["a", "man", "plays"], ["a", "dog", "runs"], steps=64)
    assert a1.shape == (3,) and a2.shape == (3,)
    assert delta < 0.05  # IG axiom: sum of attributions ~ f(x) - f(baseline)


def test_integrated_gradients_adaptive_steps(tiny_cross) -> None:  # noqa: ANN001
    # Starting from 2 steps, the step count must grow until completeness holds.
    _, _, delta = integrated_gradients(
        tiny_cross, ["a", "man", "plays"], ["a", "dog", "runs"], steps=2, max_steps=512, rel_tol=0.01
    )
    with torch.no_grad():
        enc = tiny_cross.tokenize(["a man plays"], ["a dog runs"])
        ids = enc["input_ids"]
        special = torch.isin(ids, torch.tensor(tiny_cross.tokenizer.all_special_ids))
        base = torch.where(special, ids, torch.full_like(ids, tiny_cross.tokenizer.pad_token_id))
        emb = tiny_cross.backbone.get_input_embeddings()
        gap = abs(
            float(tiny_cross.logits_from_embeds(emb(ids), enc["attention_mask"])[0])
            - float(tiny_cross.logits_from_embeds(emb(base), enc["attention_mask"])[0])
        )
    assert delta <= 0.01 * gap + 1e-6
