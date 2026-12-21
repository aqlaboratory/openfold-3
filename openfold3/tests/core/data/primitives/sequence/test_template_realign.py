# Copyright 2026 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests of the Kalign realignment of template hits onto their structure sequence.

Expected pairs are hand cases whose Kalign alignments were checked by running Kalign.
"""

from datetime import date
from unittest.mock import patch

import numpy as np
import pytest

from openfold3.core.data.primitives.sequence import template_realign
from openfold3.core.data.primitives.sequence.template_hit_filter import (
    HitDescription,
    RejectReason,
    TemplateHitFilter,
    TemplateHitFilterSettings,
    new_rep_scan_state,
    query_to_hit_mapping,
)
from openfold3.core.data.primitives.sequence.template_realign import (
    TemplateMappingError,
    realign_hit_to_structure,
)
from openfold3.tests.utils.template_helpers import (
    in_memory_reader,
    make_hit_row,
    make_metadata,
    metadata_index,
)

# A hit of 12 residues (seqres span 1-12 of a 12-residue entry) against a 16-residue
# query, and two structure sequences that differ from the seqres in length
QUERY = "MKSVLEEGRWTPQAAD"
HIT = "MKSVLEEGRWTP"
HIT_ROW = HIT + "----"
# One residue more than the seqres (an A after the second E)
STRUCTURE_LONGER = "MKSVLEEAGRWTP"
# One residue less (one E missing)
STRUCTURE_SHORTER = "MKSVLEGRWTP"


@pytest.fixture
def kalign_calls():
    """Records the sequences of every Kalign call of the realignment, then runs
    Kalign."""
    calls = []
    real = template_realign.run_kalign

    def spy(sequences):
        calls.append(list(sequences))
        return real(sequences)

    with patch.object(template_realign, "run_kalign", spy):
        yield calls


def _hit(start=1, end=12, full_length=12):
    return HitDescription("1abc", "A", start, end, full_length, True)


def _pairs(*ranges):
    """0-based (hit, structure) pairs from (hit_start, structure_start, n) runs."""
    return np.array(
        [(h + k, s + k) for h, s, n in ranges for k in range(n)], dtype=np.int64
    )


# ---------------------------------------------------------------------------
# realign_hit_to_structure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "structure, expected",
    [
        pytest.param(
            STRUCTURE_LONGER,
            # MKSVLEE-GRWTP / MKSVLEEAGRWTP: the structure's A has no partner
            _pairs((0, 0, 7), (7, 8, 5)),
            id="insertion_in_structure",
        ),
        pytest.param(
            STRUCTURE_SHORTER,
            # MKSVLEEGRWTP / MKSVL-EGRWTP: hit residue 6 (the first E) is left out
            _pairs((0, 0, 5), (6, 5, 6)),
            id="deletion_in_structure",
        ),
    ],
)
def test_realign_hand_cases(structure, expected):
    pairs = realign_hit_to_structure(HIT.encode(), structure.encode())

    np.testing.assert_array_equal(pairs, expected)
    assert pairs.dtype == np.int64


def test_realign_pairs_every_column_whatever_the_letters():
    """A point substitution still pairs the two residues."""
    pairs = realign_hit_to_structure(b"MKTAYIAKQRQ", b"MKTAYWAKQRQ")

    np.testing.assert_array_equal(pairs, _pairs((0, 0, 11)))


@pytest.mark.parametrize(
    "kalign_result",
    [
        pytest.param(["A--", "CD-"], id="hit_residues_lost"),
        pytest.param(["AB", "C-"], id="structure_residues_lost"),
    ],
)
def test_realign_rejects_unusable_kalign_results(kalign_result):
    with (
        patch.object(template_realign, "run_kalign", lambda seqs, **kw: kalign_result),
        pytest.raises(TemplateMappingError),
    ):
        realign_hit_to_structure(b"AB", b"CD")


def test_realign_turns_a_kalign_failure_into_a_mapping_error():
    def fail(sequences, **kwargs):
        raise RuntimeError("kalign crashed")

    with (
        patch.object(template_realign, "run_kalign", fail),
        pytest.raises(TemplateMappingError, match="kalign crashed"),
    ):
        realign_hit_to_structure(b"MKSV", b"MKSAV")


def test_realign_aligns_a_nucleotide_like_hit_as_protein():
    """A hit made of A and G only is still aligned with the protein alphabet: each
    residue lands on the same letter one position on."""
    pairs = realign_hit_to_structure(b"AAAAAAAAAAGGGG", b"WAAAAAAAAAAGGGGW")

    np.testing.assert_array_equal(pairs, _pairs((0, 1, 14)))


# ---------------------------------------------------------------------------
# When query_to_hit_mapping realigns
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "structure, full_length, n_calls",
    [
        pytest.param(HIT + "QQ", 14, 0, id="slice_equals_hit"),
        pytest.param("MKSVLEEGRWTA", 12, 0, id="letters_differ_same_length"),
        pytest.param(STRUCTURE_SHORTER, 12, 1, id="letters_differ_structure_shorter"),
        pytest.param(STRUCTURE_LONGER, 12, 1, id="letters_differ_structure_longer"),
        # Without a seqres length, only the residues at the span are trusted
        pytest.param(HIT + "QQ", None, 0, id="no_length_slice_equals_hit"),
        pytest.param("MKSVLEEGRWTA", None, 1, id="no_length_letters_differ"),
    ],
)
def test_realignment_trigger(kalign_calls, structure, full_length, n_calls):
    pairs = query_to_hit_mapping(
        HIT_ROW.encode(), _hit(full_length=full_length), structure.encode()
    )

    assert len(kalign_calls) == n_calls
    if n_calls == 0:
        # Offset path: hit residue j is structure residue start - 1 + j
        np.testing.assert_array_equal(pairs, _pairs((0, 0, 12)))


def test_realigned_map_is_composed_with_the_query_walk():
    """Query positions whose hit residue is unpaired are dropped, the others take the
    Kalign partner of their hit residue."""
    # Query residue 1 is deleted in the hit and the hit has an insertion (k) that
    # Kalign pairs with a structure residue but the walk never maps
    row = b"-MKSVLkEEGRWTP-"
    hit_residues = "MKSVLKEEGRWTP"
    structure = "MKSVLKEGRWTP"  # one E missing; length differs from the seqres (13)
    pairs = query_to_hit_mapping(
        row, HitDescription("1abc", "A", 1, 13, 13, True), structure.encode()
    )

    realigned = realign_hit_to_structure(hit_residues.encode(), structure.encode())
    to_structure = dict(realigned.tolist())
    # Walk: query 1..5 <- hit 0..4, query 6..12 <- hit 6..12 (hit 5 is the insert)
    walk = [(q, h) for q, h in zip(range(1, 6), range(5), strict=True)]
    walk += [(q, h) for q, h in zip(range(6, 13), range(6, 13), strict=True)]
    expected = [[q, to_structure[h]] for q, h in walk if h in to_structure]
    assert pairs.tolist() == expected
    assert len(expected) < len(walk)


# ---------------------------------------------------------------------------
# Through the filter
# ---------------------------------------------------------------------------


def _select(structures):
    """One 12-residue hit per structure sequence, all against QUERY."""
    rows, records = [], []
    for k, structure in enumerate(structures):
        pdb_id = f"{k + 1}abc"
        rows.append(
            make_hit_row(
                k + 1,
                f"{pdb_id}_A/1-12",
                HIT_ROW,
                "mol:protein length:12",
                n_match_columns=len(QUERY),
            )
        )
        records.append(
            make_metadata(pdb_id, "A", "A", structure, release_date=date(2000, 1, 1))
        )
    filt = TemplateHitFilter(TemplateHitFilterSettings(), structure_mode=None)
    reader = in_memory_reader(rows, QUERY)
    state = new_rep_scan_state(reader, None)
    result = filt.select(state, None, 20, metadata_index(records), lambda s: reader)
    return result, state


@pytest.mark.parametrize(
    "structure, pairs, dedup_key",
    [
        (STRUCTURE_LONGER, _pairs((0, 0, 7), (7, 8, 5)), b"MKSVLEEGRWTP----"),
        # The unpaired query position is dropped
        (STRUCTURE_SHORTER, _pairs((0, 0, 5), (6, 5, 6)), b"MKSVL-EGRWTP----"),
    ],
)
def test_realigned_row_is_selected(structure, pairs, dedup_key):
    result, state = _select([structure])

    (candidate,) = result
    np.testing.assert_array_equal(candidate.idx_map, pairs + 1)
    assert state.evals[0].dedup_key == dedup_key


def test_kalign_failure_rejects_the_row_and_the_walk_continues():
    real = template_realign.run_kalign

    def fail_on_shorter(sequences, **kwargs):
        if sequences[1] == STRUCTURE_SHORTER:
            raise RuntimeError("kalign crashed")
        return real(sequences, **kwargs)

    with patch.object(template_realign, "run_kalign", fail_on_shorter):
        result, state = _select([STRUCTURE_SHORTER, STRUCTURE_LONGER])

    assert [c.row_index for c in result] == [2]
    assert state.evals[0] is RejectReason.MAPPING_ERROR
