"""Forward passes of baselines and of tiny random neural models (offline)."""

import numpy as np
import pytest
import torch

from models.advanced import POOLINGS, BiEncoder, CrossEncoder, count_parameters, pool
from models.baseline import TfidfCosineBaseline, jaccard
from models.utils import rescale_cosine, set_seed
from src.training import TrainConfig, bi_encoder_loss, cross_encoder_loss, make_loader, train_model


def test_jaccard_cases() -> None:
    assert jaccard(["a", "b"], ["a", "b"]) == 1.0
    assert jaccard(["a"], ["b"]) == 0.0
    assert jaccard([], []) == 1.0
    assert jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)


def test_tfidf_cosine_identical_and_disjoint() -> None:
    m = TfidfCosineBaseline().fit(["a man plays guitar", "a dog runs fast", "the cat eats"])
    pred = m.predict(["a man plays guitar", "a man plays guitar"], ["a man plays guitar", "the cat eats"])
    assert pred[0] == pytest.approx(5.0)
    assert pred[1] == pytest.approx(0.0)


def test_rescale_cosine_clips() -> None:
    np.testing.assert_allclose(rescale_cosine(np.array([-0.5, 0.5, 1.2])), [0.0, 2.5, 5.0])


def test_pool_mean_ignores_padding() -> None:
    h = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    m = torch.tensor([[1, 1, 0]])
    assert torch.allclose(pool(h, m, "mean"), torch.tensor([[2.0, 2.0]]))
    assert torch.allclose(pool(h, m, "max"), torch.tensor([[3.0, 3.0]]))
    assert torch.allclose(pool(h, m, "cls"), torch.tensor([[1.0, 1.0]]))


def test_pool_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError):
        pool(torch.zeros(1, 2, 2), torch.ones(1, 2), "sum")


@pytest.mark.parametrize("pooling", POOLINGS)
def test_bi_encoder_forward_shape_and_range(tiny_bi: BiEncoder, pooling: str) -> None:
    tiny_bi.pooling = pooling
    cos = tiny_bi(["a man plays guitar", "a dog"], ["a woman plays piano", "the cat runs"])
    assert cos.shape == (2,)
    assert torch.all(cos <= 1.0001) and torch.all(cos >= -1.0001)


def test_bi_encoder_identical_sentences_score_five(tiny_bi: BiEncoder) -> None:
    pred = tiny_bi.predict(["a red car"], ["a red car"])
    assert pred[0] == pytest.approx(5.0, abs=1e-3)


def test_bi_encoder_is_symmetric(tiny_bi: BiEncoder) -> None:
    a = tiny_bi.predict(["a man eats food"], ["two dogs run"])
    b = tiny_bi.predict(["two dogs run"], ["a man eats food"])
    assert a[0] == pytest.approx(b[0], abs=1e-5)


def test_bi_encoder_token_embeddings(tiny_bi: BiEncoder) -> None:
    toks, emb = tiny_bi.token_embeddings("a man plays guitar")
    assert len(toks) == emb.shape[0] == 4
    assert emb.shape[1] == 32


def test_cross_encoder_forward_and_predict_range(tiny_cross: CrossEncoder) -> None:
    logits = tiny_cross(["a man plays"], ["a woman sits"])
    assert logits.shape == (1,)
    pred = tiny_cross.predict(["a man plays", "a dog"], ["a woman sits", "a cat"])
    assert pred.shape == (2,)
    assert np.all((pred >= 0) & (pred <= 5))


def test_losses_backpropagate(tiny_bi: BiEncoder, tiny_cross: CrossEncoder) -> None:
    batch = {"s1": ["a man plays", "a dog runs"], "s2": ["a woman plays", "a cat eats"], "score": [4.0, 1.0]}
    for model, fn in ((tiny_bi, bi_encoder_loss), (tiny_cross, cross_encoder_loss)):
        model.train()
        loss = fn(model, batch)
        loss.backward()
        grads = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
        assert loss.item() >= 0 and sum(grads) > 0


def test_make_loader_is_deterministic() -> None:
    import pandas as pd

    df = pd.DataFrame({"s1": list("abcdefgh"), "s2": list("hgfedcba"), "score": range(8)})
    a = [b["s1"] for b in make_loader(df, 3, seed=5)]
    b = [b["s1"] for b in make_loader(df, 3, seed=5)]
    assert a == b


def test_train_model_reduces_loss(tiny_bi: BiEncoder) -> None:
    import pandas as pd

    set_seed(0)
    df = pd.DataFrame(
        {
            "s1": ["a man plays guitar", "a dog runs", "two cats eat", "a red car"] * 4,
            "s2": ["a man plays piano", "a cat sits", "two cats eat food", "a blue car"] * 4,
            "score": [3.5, 1.0, 4.5, 2.0] * 4,
        }
    )
    cfg = TrainConfig("bi", "tiny", lr=5e-3, epochs=8, batch_size=4, seed=0, warmup_ratio=0.0)
    hist = train_model(tiny_bi, bi_encoder_loss, df, cfg, "cpu", dev_df=df, log=False)
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert "dev_spearman" in hist[-1]


def test_bi_encoder_save_load_roundtrip(tiny_bi: BiEncoder, tmp_path) -> None:  # noqa: ANN001
    tiny_bi.pooling = "max"
    tiny_bi.save(tmp_path / "m")
    loaded = BiEncoder.load(tmp_path / "m")
    assert loaded.pooling == "max"
    np.testing.assert_allclose(loaded.predict(["a dog"], ["a cat"]), tiny_bi.predict(["a dog"], ["a cat"]), atol=1e-5)


def test_count_parameters_positive(tiny_cross: CrossEncoder) -> None:
    assert count_parameters(tiny_cross) > count_parameters(tiny_cross.backbone)


def test_train_config_name_is_unique() -> None:
    a = TrainConfig("bi", "m", 2e-5, 4, 16, 42)
    b = TrainConfig("bi", "m", 2e-5, 4, 16, 13)
    assert a.name != b.name and "seed42" in a.name
