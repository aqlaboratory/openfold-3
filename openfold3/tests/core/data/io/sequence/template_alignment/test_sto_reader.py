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

"""Stockholm template alignment reader: format and contract cases."""

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from openfold3.core.data.io.sequence.template_alignment import (
    AlignmentErrorReason,
    AlignmentReadError,
    AlignmentReaderSettings,
    AlignmentSource,
    AlignmentStore,
    QueryRow,
    open_alignment_reader,
    sniff_template_alignment_format,
)
from openfold3.core.data.io.sequence.template_alignment import (
    sto_stride as sto_stride_module,
)
from openfold3.core.data.io.sequence.template_alignment.a3m import A3mReader
from openfold3.core.data.io.sequence.template_alignment.base import (
    EMPTY_ALIGNMENT_MARKER,
)
from openfold3.core.data.io.sequence.template_alignment.sqlite_chunks import (
    SqliteChunkReader,
)
from openfold3.core.data.io.sequence.template_alignment.sto_stride import (
    StoStrideReader,
)
from openfold3.tests.utils.template_helpers import (
    FixtureRow,
    match_mask,
    read_all_rows,
    render_sto,
    synthetic_alignment,
    write_alignment_store,
    write_sto,
)

# compression.zstd is in the standard library from Python 3.14
zstd = pytest.importorskip("compression.zstd")

INPUTS = Path(__file__).parents[5] / "test_data" / "template_alignments" / "inputs"
INFERENCE = AlignmentReaderSettings()
TRAINING = AlignmentReaderSettings(require_query=True, empty_requires_marker=True)


def _source(path) -> AlignmentSource:
    return AlignmentSource.from_file(Path(path))


def _write_text(path: Path, text: str) -> AlignmentSource:
    path.write_text(text)
    return _source(path)


def _read(source, settings=INFERENCE):
    with open_alignment_reader(source, settings=settings) as reader:
        return reader, read_all_rows(reader)


def _open_error(source, settings=INFERENCE) -> AlignmentErrorReason:
    with pytest.raises(AlignmentReadError) as e:
        open_alignment_reader(source, settings=settings)
    return e.value.reason


def _sto(rows, **kwargs) -> str:
    kwargs.setdefault("rf", match_mask(rows[0].columns))
    return render_sto(rows, **kwargs)


def _expected(rows) -> list[tuple[str, str, bytes]]:
    """``(name, description, aligned)`` of the hit rows of a synthetic alignment with a
    query row and no defects."""
    return [
        (r.name, r.description, r.columns.replace(".", "").encode()) for r in rows[1:]
    ]


def _fields(rows) -> list[tuple[str, str, bytes]]:
    return [(r.name, r.description, r.aligned) for r in rows]


# ---------------------------------------------------------------------------
# Query row and hits
# ---------------------------------------------------------------------------


def test_hmmalign_query_row_values(tmp_path):
    query = FixtureRow(
        "7abc_A", "m-SADAKL", "[subseq from] mol:protein length:7  Q", "7abc_A/1-7"
    )
    hits = [
        FixtureRow("1hit_A/2-7", ".-SADAKL", "[subseq from] mol:protein length:9  ONE"),
        FixtureRow(
            "7abc_A/1-7", "m-SADAKL", "[subseq from] mol:protein length:7  SELF"
        ),
    ]
    source = _write_text(tmp_path / "a.sto", _sto([query, *hits], block_width=3))
    reader, rows = _read(source)
    assert reader.query == QueryRow("7abc_A", "MSADAKL", 7)
    assert reader.n_match_columns == 7
    assert [r.row_index for r in rows] == [1, 2]
    assert rows[0].name == "1hit_A/2-7"
    assert rows[0].aligned == b"-SADAKL"
    # The self-hit is an ordinary hit (rejecting it is the filter's job)
    assert rows[1].name == "7abc_A/1-7"
    assert rows[1].description == "[subseq from] mol:protein length:7  SELF"
    assert rows[1].aligned == b"m-SADAKL"
    assert rows[1].defect is None


def test_fixture_hmmalign_file():
    reader, rows = _read(_source(INPUTS / "sto_hmmalign.sto"))
    assert reader.query.name == "7cnw_A"
    assert len(reader.query.sequence) == reader.n_match_columns
    assert rows[0].row_index == 1 and rows[0].name == "2jsf_A/4-73"
    assert rows[0].description == (
        "[subseq from] mol:protein length:117  domain III of ENVELOPE PROTEIN E"
    )


def test_no_query_row():
    source = _source(INPUTS / "sto_hmmsearch_same_seq.sto")
    reader, rows = _read(source)
    assert reader.query is None
    assert rows[0].row_index == 1 and rows[0].name == "6l06_A/15-267"
    assert reader.n_match_columns > 0
    assert _open_error(source, TRAINING) == AlignmentErrorReason.NO_QUERY_ROW


def test_description_join_is_positional(tmp_path):
    rows = [
        FixtureRow("1qry_A", "ACDEF", "q", "1qry_A/1-5"),
        FixtureRow("1abc_A/1-5", "ACDEF", "first   text\twith  gaps"),
        # Repeated identical names: separate rows, each with its own description
        FixtureRow("1abc_A/1-5", "AC-EF", "second"),
        FixtureRow("1abc_B/1-5", "ACDEF", ""),
    ]
    text = _sto(rows)
    # A non-DE #=GS feature is skipped
    text = text.replace("#=GS 1abc_B", "#=GS 1abc_B/1-5 AC P12345\n#=GS 1abc_B", 1)
    _, got = _read(_write_text(tmp_path / "a.sto", text))
    assert [r.description for r in got] == ["first   text\twith  gaps", "second", ""]
    assert [r.aligned for r in got] == [b"ACDEF", b"AC-EF", b"ACDEF"]


def test_gs_order(tmp_path):
    rows = synthetic_alignment(10, n_match=30, seed=1)
    # The first #=GS line out of order: error at open
    source = _write_text(tmp_path / "a.sto", _sto(rows, gs_order=[1, 0, *range(2, 11)]))
    assert _open_error(source) == AlignmentErrorReason.GS_ORDER


def test_rf_rules(tmp_path):
    rows = synthetic_alignment(5, n_match=40, seed=5)
    # No RF line
    source = _write_text(tmp_path / "none.sto", _sto(rows, rf=None))
    assert _open_error(source) == AlignmentErrorReason.RF_MISSING
    # RF line in only some blocks
    lines = _sto(rows, block_width=20).split("\n")
    first_rf = next(i for i, line in enumerate(lines) if line.startswith("#=GC RF"))
    del lines[first_rf]
    source = _write_text(tmp_path / "some.sto", "\n".join(lines))
    assert _open_error(source) == AlignmentErrorReason.RF_INCONSISTENT


def test_file_level_errors(tmp_path):
    rows = synthetic_alignment(5, n_match=30, seed=7)
    source = _write_text(tmp_path / "noterm.sto", _sto(rows, terminator=False))
    assert _open_error(source) == AlignmentErrorReason.TRUNCATED_FILE
    text = _sto(rows).replace("# STOCKHOLM 1.0", "# NOT", 1)
    source = _write_text(tmp_path / "header.sto", text)
    assert _open_error(source) == AlignmentErrorReason.BAD_HEADER


def test_query_only_file(tmp_path):
    rows = synthetic_alignment(0, n_match=30, seed=8)
    source = _write_text(tmp_path / "a.sto", _sto(rows))
    with open_alignment_reader(source, settings=TRAINING) as reader:
        assert reader.query is not None
        assert not reader.exhausted
        assert len(reader.read(10)) == 0
        assert reader.exhausted and reader.truncated_at is None


# ---------------------------------------------------------------------------
# Empty files and compression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, content",
    [("hmm_output.sto", b""), ("hmm_output.sto.zst", zstd.compress(b""))],
    ids=["sto", "sto_zst"],
)
@pytest.mark.parametrize("marker", [True, False])
def test_empty_files(tmp_path, name, content, marker):
    # A .sto.zst is empty if its decompressed content is empty
    path = tmp_path / name
    path.write_bytes(content)
    if marker:
        (tmp_path / EMPTY_ALIGNMENT_MARKER).touch()
    source = _source(path)

    # Inference: no hits, whatever the marker
    with open_alignment_reader(source, settings=INFERENCE) as reader:
        assert reader.empty_file and reader.query is None and reader.exhausted
        assert len(reader.read(5)) == 0

    # Training: an empty file with the marker means no hits
    if marker:
        with open_alignment_reader(source, settings=TRAINING) as reader:
            assert reader.empty_file and len(reader.read(5)) == 0
    else:
        assert _open_error(source, TRAINING) == AlignmentErrorReason.EMPTY_UNMARKED


def test_corrupt_zst(tmp_path):
    path = tmp_path / "a.sto.zst"
    path.write_bytes(b"\x28\xb5\x2f\xfd not zstd")
    assert _open_error(_source(path)) == AlignmentErrorReason.DECOMPRESS


# ---------------------------------------------------------------------------
# Dispatch and the small-file rule
# ---------------------------------------------------------------------------


def test_dispatch(tmp_path):
    rows = synthetic_alignment(3, n_match=20, seed=16)
    rf = match_mask(rows[0].columns)
    sto = write_sto(tmp_path / "x" / "hmm_output.sto", rows, rf=rf)
    zst = write_sto(tmp_path / "x" / "hmm_output.sto.zst", rows, rf=rf, zst=True)
    a3m = tmp_path / "x" / "hmm_output.a3m"
    a3m.write_text(">1qry_A\nACDEF\n")
    a3m_zst = tmp_path / "x" / "hmm_output.a3m.zst"
    a3m_zst.write_bytes(zstd.compress(b">1qry_A\nACDEF\n"))
    store = write_alignment_store(tmp_path / "store.sqlite", {"1rep_A": sto})

    def kind_of(source):
        with open_alignment_reader(source, settings=INFERENCE) as reader:
            return type(reader)

    assert kind_of(_source(sto)) is StoStrideReader
    assert kind_of(_source(zst)) is StoStrideReader
    assert kind_of(_source(a3m)) is A3mReader
    assert kind_of(_source(a3m_zst)) is A3mReader
    assert kind_of(AlignmentStore(store).source("1rep_A")) is SqliteChunkReader

    for name in ("hits.m8", "hmm_output.sto.gz", "1abc_A.npz"):
        path = tmp_path / name
        path.write_bytes(b"x")
        assert _open_error(_source(path)) == AlignmentErrorReason.UNSUPPORTED_SUFFIX


def test_small_file_path(tmp_path):
    rows = synthetic_alignment(3000, n_match=60, seed=17)
    source = _write_text(tmp_path / "a.sto", _sto(rows, block_width=30))
    for threshold, kind in [
        # Below the threshold: one whole-file read; at it: byte ranges only
        (source.size + 1, sto_stride_module._MemoryBytes),
        (source.size, sto_stride_module._FileBytes),
    ]:
        with (
            patch.object(sto_stride_module, "WHOLE_FILE_BELOW_BYTES", threshold),
            open_alignment_reader(source, settings=INFERENCE) as reader,
        ):
            assert isinstance(reader._src, kind)
            got = read_all_rows(reader, 50)
            assert reader._prefix is None
        assert _fields(got) == _expected(rows)


# ---------------------------------------------------------------------------
# Format check for user-supplied alignments
# ---------------------------------------------------------------------------

LEGACY_STO = """# STOCKHOLM 1.0

#=GS entry1_A/1-100 mol:protein
#=GS entry2_B/50-150 mol:protein

entry1_A     MKLLVVDDA--GQKFT
entry2_B     MK--VVDDARGQGKFT
//
"""

# The earlier template_alignments/inputs/a3m_realign.a3m: hit names with
# '/start-end' but no 'length:N' description
LEGACY_A3M = """\
>2jsf_A/4-73
LQLKGMSYSMCTGKFKVVKEIAETQHGTIVIRVQYEGDGSPCKIPFEIMDLEKRHVLGRLITVNPIVTEk
>4ut6_A/291-361
kLQLKGMSYSMCTGKFKIVKEIAETQHGTIVIRVQYEGDGSPCKIPFEITDLEKRHVLGRLITVNPIVTEk"""


def _sniff(source):
    sniff_template_alignment_format(source, settings=INFERENCE)


def test_format_check_rejects_legacy_files(tmp_path):
    with pytest.raises(ValueError, match="hmmsearch/hmmalign output") as e:
        _sniff(_write_text(tmp_path / "legacy.sto", LEGACY_STO))
    assert "template_how_to.md" in str(e.value)


def test_format_check_accepts_hits_without_length(tmp_path):
    """Hit rows need no 'length:N' to have the hit form. (The rows of this file are
    not aligned to a query, which the check against a query sequence refuses.)"""
    source = _write_text(tmp_path / "legacy.a3m", LEGACY_A3M)
    _sniff(source)
    with open_alignment_reader(source, settings=INFERENCE) as reader:
        rows = reader.read(10)
    assert [(r.name, r.description, r.defect) for r in rows] == [
        ("2jsf_A/4-73", "", None),
        ("4ut6_A/291-361", "", None),
    ]


@pytest.mark.parametrize(
    "query_row, n_query, accepted",
    [
        pytest.param(True, 14, True, id="query_row"),
        pytest.param(True, 15, False, id="query_row_other_length"),
        pytest.param(False, 14, True, id="no_query_row"),
        pytest.param(False, 15, False, id="no_query_row_other_length"),
    ],
)
def test_format_check_compares_columns_to_the_query(
    tmp_path, query_row, n_query, accepted
):
    text = ">1abc_A/1-14\nMKLLVVDDAGQKFT\n"
    if query_row:
        text = ">query\nMKLLVVDDAGQKFT\n" + text
    source = _write_text(tmp_path / "x.a3m", text)
    query = "MKLLVVDDAGQKFTA"[:n_query]
    if accepted:
        sniff_template_alignment_format(
            source, settings=INFERENCE, query_sequence=query
        )
    else:
        with pytest.raises(ValueError, match="14 match columns.*15 residues"):
            sniff_template_alignment_format(
                source, settings=INFERENCE, query_sequence=query
            )


def test_format_check_rejects_an_out_of_order_row(tmp_path):
    rows = synthetic_alignment(40, n_match=30, seed=19)
    order = list(range(41))
    order[10], order[11] = order[11], order[10]
    with pytest.raises(ValueError, match="hit row 10"):
        _sniff(_write_text(tmp_path / "b.sto", _sto(rows, gs_order=order)))


def test_format_check_passes(tmp_path):
    for name in (
        "sto_hmmalign.sto",
        "sto_hmmsearch_same_seq.sto",
        "sto_hmmsearch_diff_seq.sto",
    ):
        _sniff(_source(INPUTS / name))
    empty = tmp_path / "empty.sto"
    empty.write_bytes(b"")
    _sniff(_source(empty))
    # Defect rows do not fail the check
    rows = synthetic_alignment(50, n_match=30, seed=20)
    rows[3] = FixtureRow(
        rows[3].name, rows[3].columns.replace("-", "*", 1), rows[3].description
    )
    source = _write_text(tmp_path / "defect.sto", _sto(rows))
    _sniff(source)
    assert _read(source)[1][2].defect == AlignmentErrorReason.BAD_ALPHABET


_QUERY_STO = """# STOCKHOLM 1.0

#=GS query        DE mol:protein length:14
#=GS 1abc_A/1-14  DE mol:protein length:120

query           MKLLVVDDAGQKFT
1abc_A/1-14     MKLLVVDDAGQKFT
#=GC RF         xxxxxxxxxxxxxx
//
"""

# hmmsearch output: the hits alone
_NO_QUERY_STO = """# STOCKHOLM 1.0

#=GS 1abc_A/1-14  DE mol:protein length:120

1abc_A/1-14     MKLLVVDDAGQKFT
#=GC RF         xxxxxxxxxxxxxx
//
"""


@pytest.mark.parametrize(
    "name, text, warned",
    [
        pytest.param("q.sto", _QUERY_STO, False, id="sto_query_row"),
        pytest.param("h.sto", _NO_QUERY_STO, True, id="sto_no_query_row"),
        pytest.param(
            "h.a3m", ">1abc_A/1-14\nMKLLVVDDAGQKFT\n", True, id="a3m_no_query_row"
        ),
        pytest.param("e.sto", "", False, id="empty"),
    ],
)
def test_format_check_warns_without_a_query_row(tmp_path, caplog, name, text, warned):
    """Without a query row, nothing checks the match columns against the query, so
    the user is told; the file is still used."""
    with caplog.at_level(logging.WARNING):
        _sniff(_write_text(tmp_path / name, text))

    messages = [r.getMessage() for r in caplog.records]
    assert any("has no query row" in m for m in messages) is warned
