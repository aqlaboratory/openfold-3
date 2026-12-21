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

"""Tests of the online template hit filter (``template_hit_filter.py``).

Expected values are derived by hand from the filter's rules. Outcomes are read from
the selected candidates and from what the scan state stores per row.
"""

import logging
from datetime import date
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import pytest

from openfold3.core.data.io.sequence.template_alignment import (
    AlignmentReaderSettings,
    AlignmentSource,
    QueryRow,
    open_alignment_reader,
)
from openfold3.core.data.io.structure.template_metadata import (
    DictTemplateMetadataIndex,
)
from openfold3.core.data.primitives.sequence import template_hit_filter as thf
from openfold3.core.data.primitives.sequence.template_hit_filter import (
    EvalStage,
    HitDescription,
    QueryMismatchError,
    RejectReason,
    RepScanState,
    RowEvaluation,
    TemplateHitFilter,
    TemplateHitFilterSettings,
    new_rep_scan_state,
    parse_hit_description,
    query_to_hit_mapping,
)
from openfold3.tests.utils.template_helpers import (
    FixtureRow,
    InMemoryAlignmentReader,
    in_memory_reader,
    make_hit_row,
    make_metadata,
    metadata_index,
    write_sto,
)

# A 20-residue query and three related template sequences (also used by the ported
# domain-row and deduplication cases)
QUERY = "MKTAYIAKQRQISFVKSHFS"
SEQ_1 = "MKTAYIAKQRQLSFVKAHFS"
SEQ_2 = "MRTAYIGKQRQISFVKSHWS"
SEQ_OTHER = "MKSAYIAKQRQISFVRSHFA"
D2000 = date(2000, 1, 1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _match_columns(aligned: str) -> int:
    return sum(1 for c in aligned if not c.islower())


def _rows(*specs, n_match_columns: int | None = None):
    """Hit rows from ``(name, aligned[, description])`` specs, numbered from 1."""
    rows = []
    for i, (name, aligned, *rest) in enumerate(specs, start=1):
        n = n_match_columns if n_match_columns is not None else _match_columns(aligned)
        rows.append(
            make_hit_row(i, name, aligned, rest[0] if rest else None, n_match_columns=n)
        )
    return rows


def _filter(*, structure_mode=None, **settings):
    return TemplateHitFilter(
        TemplateHitFilterSettings(**settings), structure_mode=structure_mode
    )


class Run(NamedTuple):
    result: list
    state: RepScanState
    reader: InMemoryAlignmentReader
    cutoff: date | None

    @property
    def kept(self) -> list[int]:
        return [c.row_index for c in self.result]

    @property
    def outcomes(self) -> dict[int, str]:
        """Per evaluated row: ``"kept"``, its stored reject reason, ``"date"`` (passed
        every check but released after the cutoff) or ``"duplicate"``."""
        kept = set(self.kept)
        out = {}
        for i, e in enumerate(self.state.evals, start=1):
            if i in kept:
                out[i] = "kept"
            elif isinstance(e, RejectReason):
                out[i] = e.value
            elif e is not None:
                late = self.cutoff is not None and e.metadata.release_date > self.cutoff  # type: ignore[union-attr]
                out[i] = "date" if late else "duplicate"
        return out


def _run(
    rows,
    records,
    *,
    query=QUERY,
    cutoff=None,
    max_hits=20,
    filt=None,
    state=None,
    reader=None,
):
    """Runs one ``select``; pass ``state``/``reader`` to continue an earlier run."""
    filt = filt or _filter()
    reader = reader or in_memory_reader(rows, query)
    if state is None:
        state = new_rep_scan_state(reader, None)
    index = (
        records
        if isinstance(records, DictTemplateMetadataIndex)
        else metadata_index(records)
    )
    result = filt.select(state, cutoff, max_hits, index, lambda s, r=reader: r)
    return Run(result, state, reader, cutoff)


def _one(
    aligned,
    structure=None,
    *,
    start=1,
    full_length=None,
    description=None,
    query=QUERY,
    filt=None,
    record=True,
    **record_kwargs,
):
    """Outcome of a single hit row of ``1abc_A`` against ``query``."""
    letters = aligned.replace("-", "").upper()
    structure = letters if structure is None else structure
    name = f"1abc_A/{start}-{start + len(letters) - 1}"
    if description is None:
        description = f"mol:protein length:{full_length or len(structure)}"
    rows = _rows((name, aligned, description), n_match_columns=len(query))
    records = (
        [make_metadata("1abc", "A", "A", structure, **record_kwargs)] if record else []
    )
    run = _run(rows, records, query=query, filt=filt)
    return run.outcomes[1], run


def _summary(candidates) -> list:
    """Candidates compared by value."""
    return [(c.row_index, c.template_id, c.idx_map.tolist()) for c in candidates]


@pytest.fixture
def mapped():
    """The PDB IDs of the rows the filter maps, in call order."""
    calls = []
    real = thf.query_to_hit_mapping

    def spy(aligned, hit, structure_sequence):
        calls.append(hit.pdb_id)
        return real(aligned, hit, structure_sequence)

    with patch.object(thf, "query_to_hit_mapping", spy):
        yield calls


# ---------------------------------------------------------------------------
# Description parse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, description, expected",
    [
        pytest.param(
            "1abc_A/5-63",
            "[subseq from] mol:protein length:65  KINASE",
            HitDescription("1abc", "A", 5, 63, 65, True),
            id="valid",
        ),
        pytest.param("1ABC_A/5-63", "mol:protein length:65", None, id="uppercase_id"),
        pytest.param(
            "1abc_A/5-63",
            "mol:protein",
            HitDescription("1abc", "A", 5, 63, None, True),
            id="no_length",
        ),
        pytest.param(
            "1abc_A/5-63",
            "",
            HitDescription("1abc", "A", 5, 63, None, None),
            id="no_description",
        ),
    ],
)
def test_parse_hit_description(name, description, expected):
    assert parse_hit_description(name, description) == expected


@pytest.mark.parametrize(
    "description, expected",
    [
        pytest.param("length:20", "kept", id="untagged"),
        pytest.param("mol:na length:20", "non_protein", id="nucleic_acid"),
        # The seqres length is optional: a row without one is kept
        pytest.param("mol:protein", "kept", id="no_length"),
        pytest.param("", "kept", id="no_description"),
    ],
)
def test_description_checks(description, expected):
    outcome, _ = _one(SEQ_1, description=description)
    assert outcome == expected


# ---------------------------------------------------------------------------
# CHEAP checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, expected",
    [
        pytest.param("1abc_A/1-20", "kept", id="span_matches"),
        pytest.param("1abc_A/1-21", "length_mismatch", id="off_by_one"),
        pytest.param("1abc_A/0-19", "length_mismatch", id="start_zero"),
    ],
)
def test_length_mismatch(name, expected):
    rows = _rows((name, SEQ_1))
    run = _run(rows, [make_metadata("1abc", "A", "A", SEQ_1)])
    assert run.outcomes[1] == expected


def test_malformed_row_is_rejected_first():
    # One match column too many; also an unparsable name
    rows = _rows(("not a hit", SEQ_1 + "A"), n_match_columns=20)
    run = _run(rows, [])
    assert run.outcomes == {1: "malformed_row"}


@pytest.mark.parametrize(
    "aligned, expected",
    [
        pytest.param("MKTAYIAKQ" + "-" * 11, "too_short", id="9_residues"),
        # The insertion counts as a residue: 10 residues
        pytest.param("MKTAYIAKQ" + "w" + "-" * 11, "kept", id="10_with_insertion"),
    ],
)
def test_min_hit_length(aligned, expected):
    outcome, _ = _one(aligned)
    assert outcome == expected


@pytest.mark.parametrize(
    "query, aligned, expected",
    [
        # 19/20 = 0.95 is not above the ratio
        pytest.param(QUERY, QUERY[:19] + "-", "kept", id="ratio_exactly_0.95"),
        # 39/41 = 0.951
        pytest.param(
            QUERY * 2 + "A", (QUERY * 2)[:39] + "--", "subsequence", id="0.951"
        ),
        pytest.param(QUERY, QUERY, "subsequence", id="self_hit"),
    ],
)
def test_subsequence(query, aligned, expected):
    outcome, _ = _one(aligned, query=query)
    assert outcome == expected


# ---------------------------------------------------------------------------
# METADATA checks
# ---------------------------------------------------------------------------


def test_no_metadata():
    rows = _rows(("1abc_A/1-20", SEQ_1), ("2abc_B/1-20", SEQ_2))
    # 1abc is unknown; 2abc has a chain A only
    run = _run(rows, [make_metadata("2abc", "A", "A", SEQ_2)])
    assert run.outcomes == {1: "no_metadata", 2: "no_metadata"}


@pytest.mark.parametrize(
    "mode, has_array, has_mmcif, expected",
    [
        pytest.param("arrays", False, True, "no_structure", id="arrays_without_array"),
        pytest.param("cif", False, True, "kept", id="cif_with_mmcif"),
        pytest.param(None, False, False, "no_structure", id="inference_neither"),
    ],
)
def test_structure_mode(mode, has_array, has_mmcif, expected):
    outcome, _ = _one(
        SEQ_1,
        filt=_filter(structure_mode=mode),
        has_array=has_array,
        has_mmcif=has_mmcif,
    )
    assert outcome == expected


def test_missing_structure_does_not_use_up_max_hits():
    rows = _rows(("1abc_A/1-20", SEQ_1), ("2abc_A/1-20", SEQ_2))
    records = [
        make_metadata("1abc", "A", "A", SEQ_1, has_array=False),
        make_metadata("2abc", "A", "A", SEQ_2),
    ]
    run = _run(rows, records, max_hits=1, filt=_filter(structure_mode="arrays"))
    assert run.kept == [2]
    assert run.outcomes == {1: "no_structure", 2: "kept"}


# ---------------------------------------------------------------------------
# Mapping
# ---------------------------------------------------------------------------


def _map(aligned):
    letters = aligned.replace("-", "").upper()
    hit = HitDescription("1abc", "A", 1, len(letters), len(letters), True)
    return query_to_hit_mapping(aligned.encode(), hit, letters.encode())


@pytest.mark.parametrize(
    "aligned, expected_1_based",
    [
        pytest.param("AB-cD", [[1, 1], [2, 2], [4, 4]], id="gap_and_insertion"),
        pytest.param("--AB", [[3, 1], [4, 2]], id="leading_gaps"),
        pytest.param("ab", [], id="insertions_only"),
        pytest.param("xAByz", [[1, 2], [2, 3]], id="leading_and_trailing_insertions"),
    ],
)
def test_walk_on_hand_rows(aligned, expected_1_based):
    pairs = _map(aligned)
    assert pairs.shape == (len(expected_1_based), 2)
    assert (pairs + 1).tolist() == expected_1_based


def test_offset_past_the_structure_end_is_a_row_error():
    # The structure lacks the hit's last two residues, and the seqres length equals
    # the structure's, so the offset map runs past its end
    rows = _rows(
        ("1abc_A/1-20", SEQ_1, "mol:protein length:18"), ("2abc_A/1-20", SEQ_2)
    )
    records = [
        make_metadata("1abc", "A", "A", SEQ_1[:18]),
        make_metadata("2abc", "A", "A", SEQ_2),
    ]
    run = _run(rows, records)
    assert run.outcomes == {1: "row_error", 2: "kept"}


def test_dedup_key():
    # Query positions 1-2 deleted; template letters come from the structure, which
    # differs from the row at its first residue (same length: offset map)
    aligned = "--" + SEQ_1[2:]
    structure = "W" + SEQ_1[3:] + "QQ"
    outcome, run = _one(aligned, structure, full_length=len(structure))
    assert outcome == "kept"
    e = run.state.evals[0]
    assert e.dedup_key == b"--" + structure[:18].encode()
    assert len(e.dedup_key) == len(QUERY)


# ---------------------------------------------------------------------------
# F4 (resolved residues) and F5 (coverage)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_pairs, n_resolved, expected",
    [
        pytest.param(10, 0, "not_valid", id="none_resolved"),
        pytest.param(10, 1, "kept", id="1_of_10"),
        pytest.param(11, 1, "not_valid", id="1_of_11"),
    ],
)
def test_resolved_fraction(n_pairs, n_resolved, expected):
    aligned = SEQ_1[:n_pairs] + "-" * (20 - n_pairs)
    resolved = np.zeros(n_pairs, dtype=bool)
    resolved[np.random.default_rng(n_pairs).permutation(n_pairs)[:n_resolved]] = True
    outcome, _ = _one(aligned, resolved=resolved)
    assert outcome == expected


def test_resolved_fraction_counts_all_mapped_pairs_not_the_whole_chain():
    # 10 of 30 structure residues mapped, 1 of them resolved; 20 unmapped resolved
    structure = SEQ_1[:10] + SEQ_OTHER
    resolved = np.zeros(30, dtype=bool)
    resolved[3] = True
    resolved[10:] = True
    outcome, _ = _one(
        SEQ_1[:10] + "-" * 10, structure, full_length=30, resolved=resolved
    )
    assert outcome == "kept"
    resolved[3] = False
    outcome, _ = _one(
        SEQ_1[:10] + "-" * 10, structure, full_length=30, resolved=resolved
    )
    assert outcome == "not_valid"


@pytest.mark.parametrize(
    "n_pairs, expected",
    [
        pytest.param(10, "low_coverage", id="exactly_0.1"),
        pytest.param(11, "kept", id="one_more_pair"),
    ],
)
def test_min_align_ratio(n_pairs, expected):
    query = "C" * 100
    letters = (SEQ_1 * 2)[:n_pairs]
    # Unresolved mapped residues count toward coverage (2 of n resolved)
    resolved = np.zeros(n_pairs, dtype=bool)
    resolved[:2] = True
    outcome, _ = _one(letters + "-" * (100 - n_pairs), query=query, resolved=resolved)
    assert outcome == expected


# ---------------------------------------------------------------------------
# Domain rows, duplicates and dates (ported cases)
# ---------------------------------------------------------------------------

# tgxa_A is a tandem of two domains (residues 1-20 and 31-50) with othb_B between its
# two rows
_DOM_ROWS = (
    ("tgxa_A/1-20", SEQ_1, "mol:protein length:50"),
    ("othb_B/1-20", SEQ_OTHER, "mol:protein length:20"),
    ("tgxa_A/31-50", SEQ_2, "mol:protein length:50"),
)
_DOM_RECORDS = (
    ("tgxa", "A", SEQ_1 + "GGGGSGGGGS" + SEQ_2),
    ("othb", "B", SEQ_OTHER),
)


def _records(specs, dates=None):
    return [
        make_metadata(
            pdb, chain, chain, seq, release_date=(dates or {}).get(pdb, D2000)
        )
        for pdb, chain, seq in specs
    ]


def test_domain_rows_are_separate_hits():
    run = _run(_rows(*_DOM_ROWS), _records(_DOM_RECORDS))
    candidates = run.result
    assert [(c.template_id, c.row_index) for c in candidates] == [
        ("tgxa_A", 1),
        ("othb_B", 2),
        ("tgxa_A", 3),
    ]
    assert len({c.uid for c in candidates}) == 3
    np.testing.assert_array_equal(candidates[0].idx_map[:, 1], np.arange(1, 21))
    np.testing.assert_array_equal(candidates[2].idx_map[:, 1], np.arange(31, 51))


# abca_A and xyzb_B are different entries whose chains align the same residues to the
# same query positions
_DUP_ROWS = (
    ("abca_A/1-20", SEQ_1),
    ("xyzb_B/1-20", SEQ_1),
    ("othb_B/1-20", SEQ_OTHER),
)
_DUP_RECORDS = (("abca", "A", SEQ_1), ("xyzb", "B", SEQ_1), ("othb", "B", SEQ_OTHER))


def test_dedup_keeps_the_first_copy_and_copies_do_not_count_toward_max_hits():
    run = _run(_rows(*_DUP_ROWS), _records(_DUP_RECORDS), max_hits=2)
    assert [c.template_id for c in run.result] == ["abca_A", "othb_B"]
    assert run.outcomes[2] == "duplicate"


def test_dedup_ignores_rejected_copies():
    records = _records(_DUP_RECORDS[1:])
    records.append(make_metadata("abca", "A", "A", SEQ_1, resolved=np.zeros(20, bool)))
    run = _run(_rows(*_DUP_ROWS), records)
    assert [c.template_id for c in run.result] == ["xyzb_B", "othb_B"]


def test_dedup_runs_after_the_date_check():
    """A newer, higher-ranked copy does not hide an older one from queries released
    between the two."""
    records = _records(_DUP_RECORDS, {"abca": date(2020, 1, 1)})
    rows = _rows(*_DUP_ROWS)
    for cutoff, expected in (
        (date(2010, 1, 1), ["xyzb_B", "othb_B"]),
        (date(2030, 1, 1), ["abca_A", "othb_B"]),
    ):
        assert [c.template_id for c in _run(rows, records, cutoff=cutoff).result] == (
            expected
        )


def test_release_date_cutoff_is_inclusive():
    rows = _rows(("1abc_A/1-20", SEQ_1))
    records = _records([("1abc", "A", SEQ_1)], {"1abc": date(2010, 5, 5)})
    assert _run(rows, records, cutoff=date(2010, 5, 5)).kept == [1]
    assert _run(rows, records, cutoff=date(2010, 5, 4)).outcomes == {1: "date"}


def test_candidate_from_evaluation():
    rows = _rows(("1abc_L/3-22", SEQ_1, "mol:protein length:30"))
    record = make_metadata("1abc", "L", "A", "MK" + SEQ_1 + "QQQQQQQQ")
    (candidate,) = _run(rows, [record]).result
    # The template is named by its label chain
    assert candidate.template_id == "1abc_A"
    assert (candidate.pdb_id, candidate.auth_chain_id, candidate.label_chain_id) == (
        "1abc",
        "L",
        "A",
    )
    np.testing.assert_array_equal(candidate.idx_map[:, 1], np.arange(3, 23))


# ---------------------------------------------------------------------------
# Scan state construction
# ---------------------------------------------------------------------------


def _state(rows, query_row, query_sequence, **reader_kwargs):
    reader = InMemoryAlignmentReader(rows, query=query_row, **reader_kwargs)
    return new_rep_scan_state(reader, query_sequence)


@pytest.mark.parametrize(
    "query_sequence, ok",
    [
        pytest.param(QUERY, True, id="equal"),
        pytest.param(QUERY.lower(), True, id="lowercase"),
        pytest.param(SEQ_1, False, id="different"),
    ],
)
def test_state_checks_the_query_row_against_the_chain(query_sequence, ok):
    rows = _rows(("1abc_A/1-20", SEQ_1))
    if ok:
        state = _state(rows, QueryRow("q", QUERY, 20), query_sequence)
        assert state.query_sequence == QUERY
    else:
        with pytest.raises(QueryMismatchError):
            _state(rows, QueryRow("q", QUERY, 20), query_sequence)


@patch.object(thf, "INITIAL_ROWS", 2)
def test_state_without_query_row_learns_the_length_from_the_rows():
    rows = _rows(*((f"{k}abc_A/1-20", SEQ_1) for k in range(1, 4)))
    state = _state(rows, None, QUERY.lower(), n_match_columns=20)
    assert state.query_sequence == QUERY
    assert len(state.rows) == 2  # the first read (INITIAL_ROWS)
    assert state.rows_consumed == 2

    with pytest.raises(QueryMismatchError):
        _state(rows, None, QUERY + "A", n_match_columns=20)


# ---------------------------------------------------------------------------
# Unexpected per-row errors
# ---------------------------------------------------------------------------


def test_unexpected_row_error_rejects_only_that_row(caplog):
    letters = [SEQ_1, SEQ_2, SEQ_OTHER]
    rows = _rows(*((f"{k + 1}abc_A/1-20", s) for k, s in enumerate(letters)))
    records = [make_metadata(f"{k + 1}abc", "A", "A", s) for k, s in enumerate(letters)]
    real = thf.query_to_hit_mapping
    calls = []

    def explode(aligned, hit, structure_sequence):
        calls.append(hit.pdb_id)
        if hit.pdb_id in ("1abc", "2abc"):
            raise RuntimeError("boom")
        return real(aligned, hit, structure_sequence)

    filt = _filter()
    with (
        patch.object(thf, "query_to_hit_mapping", explode),
        caplog.at_level(logging.ERROR, logger=thf.__name__),
    ):
        run = _run(rows, records, filt=filt)
        run = _run(rows, records, filt=filt, state=run.state, reader=run.reader)
    assert run.kept == [3]
    assert run.state.evals[:2] == [RejectReason.ROW_ERROR] * 2
    # Memoised: no second evaluation; one log per alignment and error type
    assert calls == ["1abc", "2abc", "3abc"]
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].exc_info is not None


# ---------------------------------------------------------------------------
# Selection: laziness, reads, state reuse and compact state
# ---------------------------------------------------------------------------


@patch.object(thf, "INITIAL_ROWS", 1)
def test_reading_and_mapping_stop_at_max_hits(mapped):
    letters = [SEQ_1, SEQ_2, SEQ_OTHER, SEQ_1[::-1], SEQ_2[::-1], SEQ_OTHER[::-1]]
    rows = _rows(*((f"{k + 1}abc_A/1-20", s) for k, s in enumerate(letters)))
    records = [make_metadata(f"{k + 1}abc", "A", "A", s) for k, s in enumerate(letters)]
    filt = _filter()
    run = _run(rows, records, filt=filt, max_hits=3)
    assert run.kept == [1, 2, 3]
    # Totals 1, 2, 4: the 3rd row arrives with the 3rd read, the 4th row was read
    # with it but never evaluated
    assert run.reader.read_calls == [1, 1, 2]
    assert mapped == ["1abc", "2abc", "3abc"]
    assert run.state.evals[3] is None

    # A later call continues; rows already mapped are not mapped again
    run = _run(rows, records, filt=filt, max_hits=5, state=run.state, reader=run.reader)
    assert run.kept == [1, 2, 3, 4, 5]
    assert mapped == ["1abc", "2abc", "3abc", "4abc", "5abc"]


def test_growth_schedule():
    rows = _rows(*((f"{k + 1}abc_A/1-20", SEQ_1) for k in range(1100)))
    run = _run(rows, [])
    # Totals 256, 512, 1024, 2048
    assert run.reader.read_calls == [256, 256, 512, 1024]


def _variant(k: int) -> str:
    """SEQ_1 with residue ``k`` replaced: a template sequence of its own."""
    return SEQ_1[:k] + "W" + SEQ_1[k + 1 :]


def _mixed_case():
    """Hand rows with every kind of outcome: rejects at each stage, copies of
    earlier rows, and release dates on both sides of the test cutoffs."""
    no_resolved = {"resolved": np.zeros(20, dtype=bool)}
    specs = [
        # name, aligned, description, record (release date, extra fields) or None
        ("1aaa_A/1-20", _variant(0), None, (D2000, {})),
        ("1bbb_A/1-9", SEQ_1[:9] + "-" * 11, None, None),  # too short
        ("1ccc_A/1-20", _variant(1), None, (date(2015, 1, 1), {})),
        ("1ddd_A/1-20", _variant(0), None, (D2000, {})),  # copy of row 1
        ("1eee_A/1-20", _variant(2), None, None),  # no record
        ("1fff_A/1-20", _variant(3), None, (D2000, no_resolved)),
        ("1ggg_A/1-20", _variant(4), "mol:na length:20", (D2000, {})),
        ("1hhh_A/1-20", _variant(5), None, (date(2005, 1, 1), {})),
        ("1iii_A/1-20", _variant(1), None, (D2000, {})),  # older copy of row 3
        ("1jjj_A/1-20", _variant(6), None, (date(2012, 1, 1), {})),
        ("1kkk_A/1-20", _variant(7), None, (D2000, {})),
        ("1lll_A/1-20", _variant(8), None, (D2000, {})),
        ("1mmm_A/1-20", _variant(9), None, (D2000, {})),
    ]
    rows = _rows(*((name, aligned, desc) for name, aligned, desc, _ in specs))
    records = [
        make_metadata(name[:4], "A", "A", aligned, release_date=day, **extra)
        for name, aligned, _, spec in specs
        if spec is not None
        for day, extra in [spec]
    ]
    return rows, metadata_index(records)


_MIXED_KEPT = {
    None: [1, 3, 8, 10, 11, 12, 13],
    date(2001, 1, 1): [1, 9, 11, 12, 13],
    date(2010, 1, 1): [1, 8, 9, 11, 12, 13],
}


def test_mixed_case_outcomes():
    rows, index = _mixed_case()
    for cutoff, kept in _MIXED_KEPT.items():
        run = _run(rows, index, cutoff=cutoff)
        assert run.kept == kept
    assert run.outcomes == {
        1: "kept",
        2: "too_short",
        3: "date",
        4: "duplicate",
        5: "no_metadata",
        6: "not_valid",
        7: "non_protein",
        8: "kept",
        9: "kept",
        10: "date",
        11: "kept",
        12: "kept",
        13: "kept",
    }


@patch.object(thf, "INITIAL_ROWS", 2)
def test_select_calls_on_one_state_equal_fresh_calls():
    """Evaluations kept in a state do not depend on the cutoff or max_hits."""
    rows, index = _mixed_case()
    queries = [(c, k) for c in _MIXED_KEPT for k in (1, 4, 20)]
    for seed in range(5):
        filt = _filter()
        reader = in_memory_reader(rows, QUERY)
        state = new_rep_scan_state(reader, None)
        for j in np.random.default_rng(seed).permutation(len(queries)):
            cutoff, max_hits = queries[j]
            shared = filt.select(state, cutoff, max_hits, index, lambda s, r=reader: r)
            fresh = _run(rows, index, cutoff=cutoff, max_hits=max_hits).result
            assert _summary(shared) == _summary(fresh)
            assert [c.row_index for c in shared] == _MIXED_KEPT[cutoff][:max_hits]


@patch.object(thf, "INITIAL_ROWS", 2)
def test_smaller_max_hits_gives_a_prefix():
    rows, index = _mixed_case()
    filt = _filter()
    for cutoff in _MIXED_KEPT:
        for order in ((4, 20), (20, 4)):
            reader = in_memory_reader(rows, QUERY)
            state = new_rep_scan_state(reader, None)
            results = {
                k: filt.select(state, cutoff, k, index, lambda s, r=reader: r)
                for k in order
            }
            assert _summary(results[4]) == _summary(results[20])[:4]


def _expected_nbytes(state) -> int:
    held = sum(
        len(r.aligned) + len(r.name) + len(r.description) + thf.ROW_NBYTES_OVERHEAD
        for r in state.rows
        if r is not None
    )
    evals = 0
    for e in state.evals:
        if isinstance(e, RowEvaluation):
            evals += thf.EVAL_NBYTES
            if e.stage == EvalStage.FULL:
                evals += e.idx_map.nbytes + len(e.dedup_key)  # type: ignore[union-attr, arg-type, operator]
        else:
            evals += thf.EVAL_SLOT_NBYTES
    return held + evals


@patch.object(thf, "INITIAL_ROWS", 4)
def test_rejected_and_mapped_rows_hold_no_row_bytes():
    rows, index = _mixed_case()
    filt = _filter()
    reader = in_memory_reader(rows, QUERY)
    state = new_rep_scan_state(reader, None)
    for cutoff, max_hits in ((date(2001, 1, 1), 2), (None, 5), (None, 20)):
        filt.select(state, cutoff, max_hits, index, lambda s: reader)
    assert state.nbytes == _expected_nbytes(state)
    for row, e in zip(state.rows, state.evals, strict=True):
        if isinstance(e, RejectReason) or (
            isinstance(e, RowEvaluation) and e.stage == EvalStage.FULL
        ):
            assert row is None


# ---------------------------------------------------------------------------
# Through a real alignment file
# ---------------------------------------------------------------------------


@patch.object(thf, "INITIAL_ROWS", 1)
def test_select_from_a_stockholm_file(tmp_path):
    fixture_rows = [FixtureRow("query", QUERY, "", gs_name="query/1-20")]
    fixture_rows += [
        FixtureRow(name, aligned, description)
        for name, aligned, description in _DOM_ROWS
    ]
    path = write_sto(tmp_path / "hmm_output.sto", fixture_rows, rf="x" * 20)
    filt = _filter()
    index = metadata_index(_records(_DOM_RECORDS))
    settings = AlignmentReaderSettings(require_query=True)
    factory_calls = []
    with open_alignment_reader(
        AlignmentSource.from_file(path), settings=settings
    ) as reader:
        state = new_rep_scan_state(reader, QUERY)

        def factory(s):
            factory_calls.append(s)
            return reader

        result = filt.select(state, None, 20, index, factory)

    expected = _run(_rows(*_DOM_ROWS), _records(_DOM_RECORDS)).result
    assert _summary(result) == _summary(expected)
    # One open reader serves every read: 1, 1, then 2 rows (the last one short)
    assert len(factory_calls) == 3
    assert state.exhausted and state.rows_consumed == 3
