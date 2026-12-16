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

"""Conformance suite: every template alignment reader returns the rows of the
Stockholm prefix parse, for every read schedule.

Reader kinds: the prefix parse (reference), the fixed-stride reader (in memory, by
byte ranges and on a ``.sto.zst``), the A3M reader on an A3M rendering of the same
rows, and the PDB alignment store built from the same file.
"""

from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import pytest

from openfold3.core.data.io.sequence.template_alignment import (
    AlignmentErrorReason,
    AlignmentReaderSettings,
    AlignmentSource,
    AlignmentStore,
    open_alignment_reader,
)
from openfold3.core.data.io.sequence.template_alignment import (
    sto_stride as sto_stride_module,
)
from openfold3.core.data.io.sequence.template_alignment.sto_stride import (
    StoStrideReader,
)
from openfold3.tests.utils.template_helpers import (
    FixtureRow,
    match_mask,
    read_all_rows,
    render_sto,
    sto_rows_to_a3m,
    synthetic_alignment,
    write_a3m,
    write_alignment_store,
)

# compression.zstd is in the standard library from Python 3.14
pytest.importorskip("compression.zstd")

INPUTS = Path(__file__).parents[5] / "test_data" / "template_alignments" / "inputs"
INFERENCE = AlignmentReaderSettings()


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    text: bytes
    # A3M records with the same rows, if the A3M reader must agree
    a3m: list[tuple[str, str, str]] | None
    # Whether the file has a query row (the store needs one)
    has_query: bool = True


def _sto(rows, **kwargs) -> str:
    kwargs.setdefault("rf", match_mask(rows[0].columns))
    return render_sto(rows, **kwargs)


def _with_row(rows, k, columns):
    rows = list(rows)
    rows[k] = FixtureRow(rows[k].name, columns, rows[k].description, rows[k].gs_name)
    return rows


def _case_hmmalign():
    rows = synthetic_alignment(40, n_match=90, insert_residue_in_query=True, seed=1)
    return Case(_sto(rows, block_width=40).encode(), sto_rows_to_a3m(rows))


def _case_no_query():
    rows = synthetic_alignment(30, n_match=60, query=False, seed=4)
    return Case(_sto(rows, block_width=50).encode(), sto_rows_to_a3m(rows), False)


def _case_defects():
    rows = synthetic_alignment(300, n_match=40, seed=7)
    for k, bad in [(1, "*"), (255, " "), (256, "é"), (257, "lower"), (300, "*")]:
        cols = rows[k].columns
        # A match column inside a block chunk (block width 30)
        j = next(
            i
            for i, c in enumerate(cols)
            if (c.isupper() or c == "-") and 0 < i % 30 < 29
        )
        new = cols[j].lower() if bad == "lower" and cols[j] != "-" else bad
        if bad == "lower" and cols[j] == "-":
            new = "a"
        rows = _with_row(rows, k, cols[:j] + new + cols[j + 1 :])
    return Case(_sto(rows, block_width=30).encode(), sto_rows_to_a3m(rows))


def _case_truncated_gs_order():
    rows = synthetic_alignment(20, n_match=60, seed=11)
    order = list(range(len(rows)))
    order[12], order[13] = order[13], order[12]
    return Case(_sto(rows, block_width=30, gs_order=order).encode(), None)


def _case_irregular_padding():
    rows = synthetic_alignment(20, n_match=60, seed=12)
    return Case(
        _sto(rows, block_width=30, regular=False).encode(), sto_rows_to_a3m(rows)
    )


def _case_fixture_hmmalign():
    return Case((INPUTS / "sto_hmmalign.sto").read_bytes(), None)


CASES = {
    "hmmalign": _case_hmmalign,
    "no_query": _case_no_query,
    "defects": _case_defects,
    "truncated_gs_order": _case_truncated_gs_order,
    "irregular_padding": _case_irregular_padding,
    "fixture_hmmalign": _case_fixture_hmmalign,
}


@dataclass
class Built:
    case: Case
    sto: AlignmentSource
    sto_zst: AlignmentSource
    a3m: AlignmentSource | None
    store: AlignmentSource | None


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from compression import zstd  # novermin: guarded by the importorskip above

    out = {}
    for name, make in CASES.items():
        case = make()
        d = tmp_path_factory.mktemp(name)
        sto = d / "hmm_output.sto"
        sto.write_bytes(case.text)
        sto_zst = d / "zst" / "hmm_output.sto.zst"
        sto_zst.parent.mkdir()
        sto_zst.write_bytes(zstd.compress(case.text))
        a3m = None
        if case.a3m is not None:
            a3m = AlignmentSource.from_file(write_a3m(d / "hmm_output.a3m", case.a3m))
        store = None
        if case.has_query:
            store_path = write_alignment_store(d / "store.sqlite", {"1rep_A": sto})
            store = AlignmentStore(store_path).source("1rep_A")
        out[name] = Built(
            case,
            AlignmentSource.from_file(sto),
            AlignmentSource.from_file(sto_zst),
            a3m,
            store,
        )
    return out


# ---------------------------------------------------------------------------
# Readers and schedules
# ---------------------------------------------------------------------------


def _open_prefix(source, settings):
    """The prefix parse alone: the fixed-stride reader, falling back at open."""
    with mock.patch.object(
        sto_stride_module, "StrideParse", side_effect=sto_stride_module._Irregular
    ):
        return StoStrideReader(source, settings=settings)


def _open_pread(source, settings):
    """The fixed-stride reader by byte ranges (no whole-file read)."""
    with mock.patch.object(sto_stride_module, "WHOLE_FILE_BELOW_BYTES", 0):
        return StoStrideReader(source, settings=settings)


def _open(source, settings):
    return open_alignment_reader(source, settings=settings)


def _opener(kind, b: Built):
    """``(source, open(source, settings))`` for a reader kind, or None."""
    return {
        "sto_prefix": (b.sto, _open_prefix),
        "sto_stride": (b.sto, _open),
        "sto_stride_pread": (b.sto, _open_pread),
        "sto_stride_zst": (b.sto_zst, _open),
        "a3m": None if b.a3m is None else (b.a3m, _open),
        "sqlite_chunks": None if b.store is None else (b.store, _open),
    }[kind]


@dataclass
class Outcome:
    rows: list
    query: object
    n_match_columns: int | None
    truncated_at: int | None


def _growth():
    yield 256
    total = 256
    while True:
        yield total
        total *= 2


def _run(source, open_reader, schedule) -> Outcome:
    sizes = {
        "read_1": iter(lambda: 1, None),
        "growth": _growth(),
        "read_all": iter(lambda: 10**6, None),
    }[schedule]
    with open_reader(source, INFERENCE) as reader:
        rows: list = []
        while batch := reader.read(next(sizes)):
            rows += batch
        assert reader.exhausted
        return Outcome(rows, reader.query, reader.n_match_columns, reader.truncated_at)


def _reference(b: Built) -> Outcome:
    return _run(b.sto, _open_prefix, "read_all")


KINDS = [
    "sto_prefix",
    "sto_stride",
    "sto_stride_pread",
    "sto_stride_zst",
    "a3m",
    "sqlite_chunks",
]


def _assert_conforms(got: Outcome, ref: Outcome):
    assert got.rows == ref.rows
    assert [r.row_index for r in got.rows] == list(range(1, len(got.rows) + 1))
    assert got.query == ref.query
    assert got.n_match_columns == ref.n_match_columns
    assert got.truncated_at == ref.truncated_at


@pytest.mark.parametrize("schedule", ["read_1", "growth"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", list(CASES))
def test_reader_conformance(built, case, kind, schedule):
    b = built[case]
    opener = _opener(kind, b)
    if opener is None:
        pytest.skip(f"{kind} does not apply to {case}")
    _assert_conforms(_run(*opener, schedule), _reference(b))


def test_reference_cases_cover_the_contract(built):
    """The cases exercise what they are named after."""
    ref = {name: _reference(b) for name, b in built.items()}
    assert ref["no_query"].query is None
    assert ref["hmmalign"].query.sequence[0].isupper()
    assert ref["truncated_gs_order"].truncated_at == 12
    defects = {r.row_index: r.defect for r in ref["defects"].rows if r.defect}
    assert defects == {
        1: AlignmentErrorReason.BAD_ALPHABET,
        255: AlignmentErrorReason.BAD_ALPHABET,
        256: AlignmentErrorReason.BAD_ALPHABET,
        257: AlignmentErrorReason.MATCH_COUNT,
        300: AlignmentErrorReason.BAD_ALPHABET,
    }


# ---------------------------------------------------------------------------
# Fixed stride -> prefix parse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case, falls_back", [("hmmalign", False), ("irregular_padding", True)]
)
def test_stride_reader_falls_back_only_when_irregular(built, case, falls_back):
    with open_alignment_reader(built[case].sto, settings=INFERENCE) as reader:
        read_all_rows(reader)
        assert (reader._prefix is not None) is falls_back


def test_fallback_mid_stream(built):
    original = sto_stride_module.StrideParse._read_rows
    calls = {"n": 0}

    def flaky(self, r0, r1):
        calls["n"] += 1
        if calls["n"] > 3:
            raise sto_stride_module._Irregular
        return original(self, r0, r1)

    with mock.patch.object(sto_stride_module.StrideParse, "_read_rows", flaky):
        b = built["hmmalign"]
        ref = _reference(b)
        # The first 3 rows by the fixed stride, the rest by the prefix parse
        _assert_conforms(_run(b.sto, _open, "read_1"), ref)
    assert calls["n"] == 4
