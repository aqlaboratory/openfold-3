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

"""A3M template alignment reader."""

from pathlib import Path

import pytest

from openfold3.core.data.io.sequence.template_alignment import (
    AlignmentErrorReason,
    AlignmentReadError,
    AlignmentReaderSettings,
    AlignmentSource,
    QueryRow,
    open_alignment_reader,
    sniff_template_alignment_format,
)
from openfold3.core.data.io.sequence.template_alignment.a3m import A3mReader
from openfold3.core.data.io.sequence.template_alignment.base import (
    EMPTY_ALIGNMENT_MARKER,
)
from openfold3.tests.utils.template_helpers import (
    read_all_rows,
    sto_rows_to_a3m,
    synthetic_alignment,
    write_a3m,
)

# compression.zstd is in the standard library from Python 3.14
zstd = pytest.importorskip("compression.zstd")

INPUTS = Path(__file__).parents[5] / "test_data" / "template_alignments" / "inputs"

INFERENCE = AlignmentReaderSettings()
TRAINING = AlignmentReaderSettings(require_query=True, empty_requires_marker=True)


def _source(path) -> AlignmentSource:
    return AlignmentSource.from_file(Path(path))


def _read_bytes(tmp_path, data: bytes, name="hmm_output.a3m", settings=INFERENCE):
    path = tmp_path / name
    path.write_bytes(data)
    with open_alignment_reader(_source(path), settings=settings) as reader:
        return reader, read_all_rows(reader)


def test_query_and_hits(tmp_path):
    data = (
        b">query\n"
        b"ACDEFGH\n"
        b">1abc_A/2-6 mol:protein length:9\n"
        b"-CDEFG-\n"
        b">2xyz_B/1-8 mol:protein length:8\n"
        b"ACDeEFGHk\n"
    )
    reader, rows = _read_bytes(tmp_path, data)
    assert reader.query == QueryRow("query", "ACDEFGH", 7)
    assert reader.n_match_columns == 7
    assert [r.row_index for r in rows] == [1, 2]
    assert rows[0].name == "1abc_A/2-6"
    assert rows[0].description == "mol:protein length:9"
    assert rows[1].aligned == b"ACDeEFGHk"
    assert all(r.defect is None for r in rows)


def test_no_query_row(tmp_path):
    data = (
        b">1abc_A/2-6 mol:protein length:9\n"
        b"-CDEFG-\n"
        b">2xyz_B/1-7 mol:protein length:8\n"
        b"ACDEFGH\n"
    )
    reader, rows = _read_bytes(tmp_path, data)
    assert reader.query is None
    # L comes from the first hit row
    assert reader.n_match_columns == 7
    assert [r.name for r in rows] == ["1abc_A/2-6", "2xyz_B/1-7"]
    path = tmp_path / "hmm_output.a3m"
    with pytest.raises(AlignmentReadError) as e:
        open_alignment_reader(_source(path), settings=TRAINING)
    assert e.value.reason == AlignmentErrorReason.NO_QUERY_ROW


def test_wrapped_zst_records(tmp_path):
    rows = synthetic_alignment(20, n_match=130, seed=1)
    records = sto_rows_to_a3m(rows)
    ref_path = write_a3m(tmp_path / "ref.a3m", records)
    path = write_a3m(tmp_path / "x.a3m.zst", records, wrap=60, zst=True)
    with A3mReader(_source(ref_path), settings=INFERENCE) as reader:
        ref = read_all_rows(reader)
    with A3mReader(_source(path), settings=INFERENCE) as reader:
        got = read_all_rows(reader)
    assert got == ref
    assert [r.aligned for r in got] == [r[2].encode() for r in records[1:]]


def test_query_length(tmp_path):
    path = tmp_path / "q.a3m"
    path.write_bytes(b">query\nACDef-\n")
    with pytest.raises(AlignmentReadError) as e:
        open_alignment_reader(_source(path), settings=INFERENCE)
    assert e.value.reason == AlignmentErrorReason.QUERY_LENGTH


def test_corrupt_zst_stream(tmp_path):
    good = zstd.compress(
        b">query\nACDEF\n" + b">1abc_A/1-5 mol:protein length:5\nACDEF\n" * 5000
    )
    path = tmp_path / "x.a3m.zst"
    path.write_bytes(good[: len(good) // 2] + b"\x00" * 64)
    with (
        pytest.raises(AlignmentReadError) as e,
        open_alignment_reader(_source(path), settings=INFERENCE) as reader,
    ):
        read_all_rows(reader)
    assert e.value.reason == AlignmentErrorReason.DECOMPRESS


@pytest.mark.parametrize("marker", [True, False])
def test_empty_zst(tmp_path, marker):
    # The empty-file rule, as for a .sto.zst: empty after decompression
    if marker:
        (tmp_path / EMPTY_ALIGNMENT_MARKER).touch()
    path = tmp_path / "hmm_output.a3m.zst"
    path.write_bytes(zstd.compress(b""))
    with open_alignment_reader(_source(path), settings=INFERENCE) as reader:
        assert reader.empty_file and len(reader.read(10)) == 0
    if marker:
        with open_alignment_reader(_source(path), settings=TRAINING) as reader:
            assert reader.empty_file
    else:
        with pytest.raises(AlignmentReadError) as e:
            open_alignment_reader(_source(path), settings=TRAINING)
        assert e.value.reason == AlignmentErrorReason.EMPTY_UNMARKED


@pytest.mark.parametrize(
    "name, query",
    [("a3m_no_realign.a3m", True), ("a3m_realign.a3m", False)],
)
def test_hmmsearch_header_inputs(name, query):
    """The committed A3M inputs: hit headers in the hmmsearch form, with and without
    a query row."""
    source = _source(INPUTS / name)
    sniff_template_alignment_format(source, settings=INFERENCE)
    with open_alignment_reader(source, settings=INFERENCE) as reader:
        rows = read_all_rows(reader)
    assert reader.n_match_columns == (253 if query else 69)
    assert (reader.query is not None) is query
    assert [r.name for r in rows] == ["2jsf_A/4-73", "4ut6_A/291-361"]
    assert all(r.defect is None for r in rows)
