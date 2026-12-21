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

"""Parity with the template alignment parsers this stack replaces.

The reader and ``query_to_hit_mapping`` must pair the same query and template
residues as the parsers of ``io/sequence/template.py`` did, for the Stockholm
files in ``test_data/template_alignments/inputs``.

``outputs/pairs/<stem>.npz`` holds what those parsers produced for each hit: the
1-based ``(query residue, template residue)`` pairs of its ``idx_map``, with the
gapped columns dropped, under the hit's ``<pdb_id>_<label chain>`` key. It is
plain arrays, written once by ``regenerate_pairs.py`` while both pipelines
exist, so that it outlives the parsers themselves.
"""

from pathlib import Path

import numpy as np
import pytest

import openfold3
from openfold3.core.data.io.sequence.template_alignment import (
    AlignmentReaderSettings,
    AlignmentSource,
    open_alignment_reader,
)
from openfold3.core.data.primitives.sequence.template_hit_filter import (
    parse_hit_description,
    query_to_hit_mapping,
)
from openfold3.tests.utils.template_helpers import read_all_rows

TEST_DIR = (
    Path(openfold3.__file__).parent / "tests" / "test_data" / "template_alignments"
)

#: The query of every file of the fixture: 7cnw chain A (253 residues)
QUERY_SEQUENCE = (
    "MLNSFKLSLQYILPKLWLTRLAGWGASKRAGWLTKLVIDLFVKYYKVDMKEAQKPDTASYRTFNEFFVRPLRDEVRPIDTDPNVLV"
    "MPADGVISQLGKIEEDKILQAKGHNYSLEALLAGNYLMADLFRNGTFVTTYLSPRDYHRVHMPCNGILREMIYVPGDLFSVNHLTA"
    "QNVPNLFARNERVICLFDTEFGPMAQILVGATIVGSIETVWAGTITPPREGIIKRWTWPAGENDGSVALLKGQEMGRFKLG"
)


def _structure_sequence(
    aligned: bytes, start: int, end: int, full_length: int
) -> bytes:
    """The seqres sequence of a hit's chain, as its metadata record would hold it.

    The hit's own residues at ``start..end`` and ``X`` elsewhere: enough for the
    mapping, which reads the sequence only to place the hit in the chain.
    """
    residues = aligned.upper().replace(b"-", b"")
    return b"X" * (start - 1) + residues + b"X" * (full_length - end)


def _mapping(row) -> dict[str, np.ndarray]:
    """``<pdb_id>_<chain>`` -> 1-based (query, template) pairs of one hit row."""
    hit = parse_hit_description(row.name, row.description)
    assert hit is not None, f"hit description does not parse: {row.name!r}"
    # The fixtures' rows all carry the seqres length the stand-in sequence needs
    assert hit.full_length is not None, f"no length: token: {row.name!r}"
    structure_sequence = _structure_sequence(
        row.aligned, hit.start, hit.end, hit.full_length
    )
    pairs = query_to_hit_mapping(row.aligned, hit, structure_sequence)
    return {f"{hit.pdb_id}_{hit.auth_chain_id}": pairs + 1}


def _read_hits(name: str) -> dict[str, np.ndarray]:
    source = AlignmentSource.from_file(TEST_DIR / "inputs" / name)
    with open_alignment_reader(source, settings=AlignmentReaderSettings()) as reader:
        rows = read_all_rows(reader)
    assert rows, f"no hit rows read from {name}"
    mappings: dict[str, np.ndarray] = {}
    for row in rows:
        assert row.defect is None, f"{row.name!r} is malformed: {row.defect}"
        mappings.update(_mapping(row))
    return mappings


@pytest.mark.parametrize("name", ["sto_hmmalign.sto", "sto_hmmsearch_same_seq.sto"])
def test_hits_pair_the_residues_the_old_parsers_paired(name):
    """Every hit of a Stockholm file maps exactly as ``StoParser`` mapped it."""
    expected = np.load(TEST_DIR / "outputs" / "pairs" / f"{Path(name).stem}.npz")
    actual = _read_hits(name)

    assert sorted(actual) == sorted(expected.files)
    for template_id, expected_pairs in expected.items():
        np.testing.assert_array_equal(
            actual[template_id], expected_pairs, err_msg=template_id
        )


@pytest.mark.xfail(
    reason="the parsers discarded the columns of a file whose first row is not the "
    "query and realigned every hit to the query with Kalign; the readers map the "
    "file's own columns",
    strict=True,
)
def test_hits_of_a_search_of_another_sequence_pair_as_the_old_parsers_paired():
    """``sto_hmmsearch_diff_seq.sto`` has no query row, and its 253 match columns
    were built for a sequence that is not the query.

    ``StoParser`` took the first row's sequence as the query only if it occurred in
    the query sequence. Here it does not, so the parser threw the alignment away and
    ran Kalign on the query and the ungapped hits. The result pairs the hits three
    query residues further along than the file's own columns do.

    The readers map the columns the file gives, and check them against the query only
    where there is a query row to check. A Stockholm search output has none, so at
    inference, where a query row is not required, a file whose columns belong to
    another sequence is mapped onto the query with no complaint.
    """
    expected = np.load(TEST_DIR / "outputs" / "pairs" / "sto_hmmsearch_diff_seq.npz")
    actual = _read_hits("sto_hmmsearch_diff_seq.sto")

    for template_id, expected_pairs in expected.items():
        np.testing.assert_array_equal(
            actual[template_id], expected_pairs, err_msg=template_id
        )
