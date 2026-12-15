import pytest

from bpe.pairs import get_pair_counts, merge_pair


@pytest.mark.parametrize(
    "ids, expected",
    [
        ([], {}),
        ([5], {}),
        ([7, 7, 7], {(7, 7): 2}),
        ([1, 2, 3, 1, 2], {(1, 2): 2, (2, 3): 1, (3, 1): 1}),
    ],
)
def test_get_pair_counts(ids, expected):
    assert get_pair_counts(ids) == expected


def test_get_pair_counts_preserves_insertion_order():
    counts = get_pair_counts([1, 2, 3, 1, 2])
    assert list(counts.keys()) == [(1, 2), (2, 3), (3, 1)]


@pytest.mark.parametrize(
    "ids, pair, new_id, expected",
    [
        ([], (1, 2), 3, []),
        ([1], (1, 2), 3, [1]),
        ([1, 3, 1], (1, 2), 3, [1, 3, 1]),
        ([5, 6, 6, 7, 9, 1], (6, 7), 99, [5, 6, 99, 9, 1]),
    ],
)
def test_merge_pair(ids, pair, new_id, expected):
    assert merge_pair(ids, pair, new_id) == expected


@pytest.mark.parametrize(
    "ids, pair",
    [
        ([1, 2, 3, 1, 2], (1, 2)),
        ([5, 6, 6, 7, 9, 1], (6, 7)),
        ([1, 2, 1, 2, 1, 2], (2, 1)),
    ],
)
def test_merge_length_invariant_for_non_overlapping_pair(ids, pair):
    # With a != b, occurrences of (a, b) can never share a token, so each
    # occurrence removes exactly one element: new_len == len(ids) - count.
    assert pair[0] != pair[1]
    count = get_pair_counts(ids)[pair]
    assert len(merge_pair(ids, pair, 99)) == len(ids) - count


def test_merge_length_invariant_breaks_for_self_pair():
    # For (a, a), get_pair_counts counts overlapping occurrences: [7, 7, 7]
    # has (7, 7) at positions 0-1 and 1-2, so count == 2. But those two
    # occurrences share the middle token, and merge_pair (left to right) can
    # only merge one of them -> [99, 7]. Length is 2, not 3 - 2 == 1.
    ids = [7, 7, 7]
    count = get_pair_counts(ids)[(7, 7)]
    merged = merge_pair(ids, (7, 7), 99)
    assert merged == [99, 7]
    assert len(merged) != len(ids) - count


def test_get_pair_counts_does_not_mutate_input():
    ids = [1, 2, 3, 1, 2]
    snapshot = list(ids)
    get_pair_counts(ids)
    assert ids == snapshot


def test_merge_pair_does_not_mutate_input():
    ids = [5, 6, 6, 7, 9, 1]
    snapshot = list(ids)
    result = merge_pair(ids, (6, 7), 99)
    assert ids == snapshot
    assert result is not ids
