import numpy as np
import pytest

from setfit.sampler import ContrastiveDataset


@pytest.mark.parametrize(
    "sampling_strategy, expected_pos_pairs, expected_neg_pairs",
    [("unique", 4, 2), ("undersampling", 2, 2), ("oversampling", 4, 4)],
)
def test_sentence_pairs_generation(sampling_strategy: str, expected_pos_pairs: int, expected_neg_pairs: int):
    sentences = np.array(["sent 1", "sent 2", "sent 3"])
    labels = np.array(["label 1", "label 1", "label 2"])

    multilabel = False

    data_sampler = ContrastiveDataset(sentences, labels, multilabel, sampling_strategy=sampling_strategy)

    assert data_sampler.len_pos_pairs == expected_pos_pairs
    assert data_sampler.len_neg_pairs == expected_neg_pairs

    pairs = [i for i in data_sampler]

    assert len(pairs) == expected_pos_pairs + expected_neg_pairs
    assert pairs[0] == {"sentence_1": "sent 1", "sentence_2": "sent 1", "label": 1.0}


@pytest.mark.parametrize(
    "sampling_strategy, expected_pos_pairs, expected_neg_pairs",
    [("unique", 6, 4), ("undersampling", 4, 4), ("oversampling", 6, 6)],
)
def test_sentence_pairs_generation_multilabel(
    sampling_strategy: str, expected_pos_pairs: int, expected_neg_pairs: int
):
    sentences = np.array(["sent 1", "sent 2", "sent 3", "sent 4"])
    labels = np.array([[1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    multilabel = True

    data_sampler = ContrastiveDataset(sentences, labels, multilabel, sampling_strategy=sampling_strategy)
    assert data_sampler.len_pos_pairs == expected_pos_pairs
    assert data_sampler.len_neg_pairs == expected_neg_pairs

    pairs = [i for i in data_sampler]
    assert len(pairs) == expected_pos_pairs + expected_neg_pairs


@pytest.mark.parametrize("strategy, expected", [("unique", 6), ("undersampling", 4), ("oversampling", 8)])
@pytest.mark.parametrize("multilabel", [False, True])
def test_exclude_self_pairs(strategy, expected, multilabel):
    labels = [[1, 0], [1, 0], [0, 1], [0, 1]] if multilabel else [0, 0, 1, 1]
    pairs = list(
        ContrastiveDataset(list("abcd"), labels, multilabel, sampling_strategy=strategy, include_self_pairs=False)
    )
    assert len(pairs) == expected
    assert all(pair["sentence_1"] != pair["sentence_2"] for pair in pairs)
    assert {pair["sentence_1"] + pair["sentence_2"] for pair in pairs if pair["label"]} == {"ab", "cd"}


def test_distinct_examples_with_identical_text():
    pairs = list(
        ContrastiveDataset(["a", "a", "b"], [0, 0, 1], False, sampling_strategy="unique", include_self_pairs=False)
    )
    assert len(pairs) == 3
    assert sum(pair["label"] for pair in pairs) == 1


@pytest.mark.parametrize("labels", [[0, 1, 2], [0, 0, 0]])
def test_excluding_self_pairs_requires_both_pair_types(labels):
    with pytest.raises(ValueError, match="include_self_pairs"):
        ContrastiveDataset(list("abc"), labels, False, include_self_pairs=False)
