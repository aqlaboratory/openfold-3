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

"""zstd handling of template alignments, through the readers of both formats."""

from unittest.mock import patch

import pytest

from openfold3.core.data.io.sequence.template_alignment import (
    AlignmentErrorReason,
    AlignmentReadError,
    AlignmentReaderSettings,
    AlignmentSource,
    compression,
    open_alignment_reader,
)
from openfold3.tests.utils.template_helpers import (
    match_mask,
    read_all_rows,
    sto_rows_to_a3m,
    synthetic_alignment,
    write_a3m,
    write_sto,
)

# compression.zstd is in the standard library from Python 3.14
zstd = pytest.importorskip("compression.zstd")

NAMES = ["hmm_output.sto.zst", "hmm_output.a3m.zst"]


def _open(path):
    return open_alignment_reader(
        AlignmentSource.from_file(path), settings=AlignmentReaderSettings()
    )


def _write_zst(path):
    rows = synthetic_alignment(200)
    if path.name.endswith(".sto.zst"):
        return write_sto(path, rows, rf=match_mask(rows[0].columns), zst=True)
    return write_a3m(path, sto_rows_to_a3m(rows), zst=True)


def _read_error(path) -> AlignmentErrorReason:
    with pytest.raises(AlignmentReadError) as e, _open(path) as reader:
        read_all_rows(reader)
    return e.value.reason


@pytest.mark.parametrize("name", NAMES)
def test_zero_byte_file_is_empty(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"")
    with _open(path) as reader:
        assert reader.empty_file and read_all_rows(reader) == []


@pytest.mark.parametrize("name", NAMES)
def test_truncated_file(tmp_path, name):
    path = _write_zst(tmp_path / name)
    path.write_bytes(path.read_bytes()[:-100])
    assert _read_error(path) == AlignmentErrorReason.DECOMPRESS


@pytest.mark.parametrize("name", NAMES)
def test_zstd_unavailable(tmp_path, name):
    # As on Python < 3.14
    path = _write_zst(tmp_path / name)
    with patch.object(compression, "zstd_available", lambda: False):
        assert _read_error(path) == AlignmentErrorReason.ZSTD_UNAVAILABLE


@pytest.mark.parametrize("name", NAMES)
def test_streamed_zst_round_trip(tmp_path, name):
    path = _write_zst(tmp_path / name)
    plain = tmp_path / name.removesuffix(".zst")
    plain.write_bytes(zstd.decompress(path.read_bytes()))
    # Streamed compression leaves the content size out of the frame header,
    # like some real monomer files
    compressor = zstd.ZstdCompressor()
    path.write_bytes(compressor.compress(plain.read_bytes()) + compressor.flush())
    assert zstd.get_frame_info(path.read_bytes()).decompressed_size is None
    with _open(path) as reader, _open(plain) as ref:
        assert reader.query == ref.query
        assert read_all_rows(reader) == read_all_rows(ref)
