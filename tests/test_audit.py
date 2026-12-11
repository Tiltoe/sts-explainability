from src.audit import normalise, overlap, pair_key


def test_pair_key_is_order_invariant():
    assert pair_key(" A  CAT ", "Dog") == pair_key("dog", "a cat")
    assert normalise("Ｆｏｏ") == "foo"


def test_overlap_counts_matching_evaluation_rows():
    train = [{"s1": "a", "s2": "b"}]
    test = [{"s1": "B", "s2": "A"}, {"s1": "a", "s2": "c"}]
    assert overlap(train, test) == 1
