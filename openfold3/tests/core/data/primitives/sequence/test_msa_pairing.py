"""Tests for ranking and truncating paired MSA rows by row-ID product."""

import math
from dataclasses import dataclass

import numpy as np
import pytest

from openfold3.core.data.primitives.sequence.msa import (
    sort_by_row_id_product,
    sort_subsample_paired_row_ids,
)


def _run(fn, row_ids: list[list[int]], *args):
    """Calls a sorter on rows given as a list and returns what it did to them.

    Each row is tagged with its input position in the species array, so the returned
    tags say where every output row came from.

    Returns:
        tuple[np.ndarray, list[int]]:
            The output row IDs as an (n_rows, n_chains) array, and for each output row
            the index of the input row it came from.
    """
    rows = np.array(row_ids, dtype=np.int64)
    per_chain = {f"C{i}": rows[:, i].copy() for i in range(rows.shape[1])}
    species = np.zeros_like(rows)
    species[:, 0] = np.arange(len(rows))

    rows_out, species_out, *_ = fn(per_chain, species, *args)

    return np.stack(list(rows_out.values()), axis=1), species_out[:, 0].tolist()


@dataclass(frozen=True)
class SortCase:
    """Rows to sort and the order they should come out in.

    Attributes:
        row_ids (list[list[int]]):
            Paired row IDs, one inner list per row and one entry per chain. -1 marks
            a chain that is unpaired in that row.
        expected_order (list[int]):
            Input row indices in the order the sorter should return them.
    """

    row_ids: list[list[int]]
    expected_order: list[int]


SORT_CASES = [
    pytest.param(
        SortCase(row_ids=[[3, 4], [1, 2], [2, 3]], expected_order=[1, 2, 0]),
        id="ascending-product",
    ),
    pytest.param(
        # 2*6 == 3*4 == 4*3: equal products stay in input order
        SortCase(row_ids=[[2, 6], [3, 4], [1, 1], [4, 3]], expected_order=[2, 0, 1, 3]),
        id="ties-keep-input-order",
    ),
    pytest.param(
        # Rows with the same number of unpaired chains are sorted among
        # themselves and stay in the slots that group occupied.
        SortCase(
            row_ids=[[5, 5, 5], [9, -1, 9], [1, 1, 1], [2, -1, 2]],
            expected_order=[2, 3, 0, 1],
        ),
        id="unpaired-groups-sorted-in-place",
    ),
    pytest.param(
        # Exact products 8e23 > 1e23 > 3.2e21 are all beyond int64 and wrap to
        # an unrelated order there.
        SortCase(
            row_ids=[[60_000] * 5, [20_000] * 5, [50_000] * 5, [1] * 5],
            expected_order=[3, 1, 2, 0],
        ),
        id="products-beyond-int64",
    ),
    pytest.param(
        # 2**64 wraps to exactly 0 in int64 and would be ranked first
        SortCase(row_ids=[[2**16] * 4, [3, 1, 1, 1]], expected_order=[1, 0]),
        id="product-wrapping-to-zero",
    ),
]


@pytest.mark.parametrize("case", SORT_CASES)
def test_sort_by_row_id_product(case: SortCase):
    rows_out, order = _run(sort_by_row_id_product, case.row_ids)

    assert order == case.expected_order
    np.testing.assert_array_equal(rows_out, np.array(case.row_ids)[case.expected_order])


def test_subsample_keeps_rows_with_smallest_products():
    row_ids = [[60_000] * 5, [20_000] * 5, [50_000] * 5, [1] * 5]

    rows_out, kept = _run(sort_subsample_paired_row_ids, row_ids, 2)

    assert kept == [3, 1]
    np.testing.assert_array_equal(rows_out, [[1] * 5, [20_000] * 5])


def test_subsample_leaves_rows_untouched_within_budget():
    row_ids = [[3, 4], [1, 2], [2, 3]]

    rows_out, kept = _run(sort_subsample_paired_row_ids, row_ids, 3)

    assert kept == [0, 1, 2]
    np.testing.assert_array_equal(rows_out, row_ids)


def test_subsample_returns_number_of_rows_kept():
    rows = np.arange(1, 11, dtype=np.int64)
    species = np.zeros((10, 2), dtype=np.int64)

    *_, n_truncated = sort_subsample_paired_row_ids(
        {"A": rows.copy(), "B": rows.copy()}, species.copy(), 4
    )
    *_, n_untouched = sort_subsample_paired_row_ids(
        {"A": rows.copy(), "B": rows.copy()}, species.copy(), 20
    )

    assert (n_truncated, n_untouched) == (4, 10)


def test_subsample_matches_exact_ranking_on_overflow_prone_rows():
    """The reproducer from issue #372, where about half the products overflow."""
    n_rows, n_chains, max_rows_paired = 12_000, 6, 8191
    row_ids = np.random.default_rng(0).integers(1, 20_000, size=(n_rows, n_chains))
    exact_products = [math.prod(map(int, row)) for row in row_ids]
    expected_kept = sorted(range(n_rows), key=exact_products.__getitem__)

    _, kept = _run(sort_subsample_paired_row_ids, row_ids.tolist(), max_rows_paired)

    assert kept == expected_kept[:max_rows_paired]
