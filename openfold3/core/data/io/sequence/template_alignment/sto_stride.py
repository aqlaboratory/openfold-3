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

"""Fixed-stride Stockholm reader, the default for ``.sto[.zst]``.

hmmalign writes interleaved Stockholm files with a fixed layout::

    # STOCKHOLM 1.0
    <blank>
    #=GS <name> DE <text>        one line per row, in row order
    <blank>
    <block>                      2 * n_rows + 2 lines, all of the same length L_b:
                                 per row a sequence line and its '#=GR <name> PP'
                                 line, then '#=GC PP_cons' and '#=GC RF'
    <blank>
    ...
    //

So row ``r`` of block ``b`` starts at ``s_b + 2 * r * (L_b + 1)``, and the first ``k``
rows of a block are one contiguous byte range, turned into rows with numpy. The
number of rows is the number of ``#=GS`` lines. Every line read is checked against
this layout. Anything else, at open or while reading, makes the reader continue with
the prefix parse (``PrefixParse`` in ``sto.py``), after the rows already read; the
rows are the same.

``.sto.zst`` files and plain files smaller than ``WHOLE_FILE_BELOW_BYTES`` are read
whole; larger plain files are read by byte ranges (``os.pread``).
"""

from __future__ import annotations

import os
import re
from typing import BinaryIO

import numpy as np

from openfold3.core.data.io.sequence.template_alignment.base import (
    AlignmentErrorReason,
    AlignmentReadError,
    BaseReader,
    ProducedRow,
    StreamEnd,
)
from openfold3.core.data.io.sequence.template_alignment.compression import (
    is_zst,
    read_maybe_zst,
)
from openfold3.core.data.io.sequence.template_alignment.sto import (
    PrefixParse,
    classify_first_row,
    gs_description,
    is_positional,
    produce_hit_row,
    rf_chunk,
)

_HEAD = b"# STOCKHOLM 1.0\n\n"
_GS0 = len(_HEAD)
_GR = np.frombuffer(b"#=GR", dtype=np.uint8)
_PP_CONS = b"#=GC PP_cons"
_WS_RUN = re.compile(rb"[ \t\r\x0b\x0c]+")
_IS_WS = np.zeros(256, dtype=bool)
_IS_WS[[9, 11, 12, 13, 32]] = True
_HASH, _SLASH, _NEWLINE = ord("#"), ord("/"), ord("\n")

#: Plain ``.sto`` files smaller than this are read whole instead of by byte ranges
WHOLE_FILE_BELOW_BYTES = 8 * 2**20

_HEADER_READ = 1 << 16
_LINE_READ = 1 << 12
_MAX_LINE = 1 << 24


class _Irregular(Exception):
    """The file does not have the fixed layout (from here on)."""


class _MemoryBytes:
    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.size = len(buf)

    def read(self, offset: int, n: int) -> bytes:
        return self.buf[offset : offset + n]


class _FileBytes:
    """Byte ranges of an open file, read with ``os.pread``."""

    def __init__(self, f: BinaryIO, size: int) -> None:
        self.fd = f.fileno()
        self.size = size

    def read(self, offset: int, n: int) -> bytes:
        n = max(0, min(n, self.size - offset))
        parts = []
        while n > 0:
            data = os.pread(self.fd, n, offset)
            if not data:
                raise AlignmentReadError(
                    AlignmentErrorReason.TRUNCATED_FILE,
                    "file became shorter while it was read",
                )
            parts.append(data)
            offset += len(data)
            n -= len(data)
        return b"".join(parts)


def _read_header(src: _MemoryBytes | _FileBytes) -> tuple[int, bytes]:
    """``(hdr_end, gs_region)``: the ``#=GS`` lines end at ``hdr_end`` (a ``\\n``
    followed by a blank line)."""
    if isinstance(src, _MemoryBytes):
        data = src.buf
        hdr_end = data.find(b"\n\n", _GS0)
    else:
        # Read the header in growing pieces until the blank line after it
        data = b""
        hdr_end = -1
        n = _HEADER_READ
        while len(data) < src.size:
            searched = len(data)
            data += src.read(len(data), n)
            hdr_end = data.find(b"\n\n", max(_GS0, searched - 1))
            if hdr_end >= 0:
                break
            n *= 2
    if hdr_end < 0 or data[: _GS0 + 4] != _HEAD + b"#=GS":
        raise _Irregular
    region = data[_GS0:hdr_end]
    n_lines = region.count(b"\n") + 1
    if region.count(b"\n#=GS") != n_lines - 1:
        raise _Irregular
    return hdr_end, region


def _read_line(src: _MemoryBytes | _FileBytes, offset: int) -> bytes:
    """The line starting at ``offset`` (without its ``\\n``)."""
    n = _LINE_READ
    while n <= _MAX_LINE:
        data = src.read(offset, n)
        end = data.find(b"\n")
        if end >= 0:
            return data[:end]
        if len(data) < n:
            break
        n *= 2
    raise _Irregular


def _name_width(line: bytes) -> int:
    """Column where the chunk of a sequence line starts."""
    if (
        not line
        or _IS_WS[line[0]]
        or _IS_WS[line[-1]]
        or line[0] == _HASH
        or line.startswith(b"//")
    ):
        raise _Irregular
    m = _WS_RUN.search(line)
    if m is None:
        raise _Irregular
    return m.end()


def _check_lines(arr: np.ndarray, line_len: int) -> None:
    """Layout of consecutive (sequence line, ``#=GR`` line) pairs."""
    if not (arr[:, line_len] == _NEWLINE).all():
        raise _Irregular
    seq = arr[0::2]
    if (arr[1::2, :4] != _GR).any():
        raise _Irregular
    first = seq[:, 0]
    if (
        _IS_WS[first].any()
        or (first == _HASH).any()
        or ((first == _SLASH) & (seq[:, 1] == _SLASH)).any()
        or _IS_WS[seq[:, line_len - 1]].any()
    ):
        raise _Irregular


def _check_names(seq: np.ndarray, name_w: int) -> None:
    """Every sequence line is ``<name><whitespace><chunk>`` with the chunk at
    ``name_w``."""
    ws = _IS_WS[seq[:, : name_w + 1]]
    if (
        ws[:, 0].any()
        or not ws[:, name_w - 1].all()
        or ws[:, name_w].any()
        # whitespace only as one run before the chunk
        or (ws[:, : name_w - 1] & ~ws[:, 1:name_w]).any()
    ):
        raise _Irregular


class StrideParse:
    """Fixed-stride parse; raises ``_Irregular`` when the layout does not hold."""

    def __init__(self, src: _MemoryBytes | _FileBytes) -> None:
        self._src = src
        hdr_end, self._gs_region = _read_header(src)
        n_rows = self._gs_region.count(b"\n") + 1

        starts, line_lens, rfs, names0, chunks0 = [], [], [], [], []
        name_w: int | None = None
        s = hdr_end + 2
        while True:
            line = _read_line(src, s)
            line_len = len(line)
            stride = line_len + 1
            width = _name_width(line)
            if name_w is None:
                name_w = width
            elif width != name_w:
                raise _Irregular
            # The first row's '#=GR' line too: later reads start at the second row
            pair = src.read(s, 2 * stride)
            if len(pair) != 2 * stride or pair.count(b"\n") != 2:
                raise _Irregular
            arr = np.frombuffer(pair, np.uint8).reshape(2, stride)
            _check_lines(arr, line_len)
            _check_names(arr[0:1], name_w)
            pp = s + 2 * n_rows * stride
            tail = src.read(pp, 2 * stride + 3)
            if (
                len(tail) < 2 * stride + 2
                or tail[line_len] != _NEWLINE
                or not tail.startswith(_PP_CONS)
                or tail[stride + line_len] != _NEWLINE
            ):
                raise _Irregular
            rf = rf_chunk(tail[stride : stride + line_len].strip())
            if rf is None or len(rf) != line_len - name_w:
                raise _Irregular
            starts.append(s)
            line_lens.append(line_len)
            rfs.append(rf)
            names0.append(line[:name_w].rstrip())
            chunks0.append(line[name_w:])
            after = tail[2 * stride :]
            next_line = pp + 2 * stride
            if after[:1] == b"\n":
                s = next_line + 1
                continue
            if after[:2] == b"//" and src.size == next_line + 2 + len(after[2:3]):
                if after[2:3] not in (b"", b"\n"):
                    raise _Irregular
                break
            raise _Irregular
        assert name_w is not None
        if any(n != names0[0] for n in names0):
            raise _Irregular
        self._name_w = name_w
        self._n_rows = n_rows
        self._blocks = list(zip(starts, line_lens))

        first_gs_end = self._gs_region.find(b"\n")
        if first_gs_end < 0:
            first_gs_end = len(self._gs_region)
        gs0 = gs_description(self._gs_region[:first_gs_end].strip())
        if gs0 is None:
            raise _Irregular
        row0 = b"".join(chunks0)
        # File-level errors of the first row are those of the prefix parse
        self.query, self.n_match_columns = classify_first_row(
            names0[0], row0, gs0, b"".join(rfs)
        )
        self._next_file_row = 1
        self._gs_next = _GS0 + first_gs_end + 1
        self._pending: ProducedRow | None = None
        if self.query is None:
            self._pending = produce_hit_row(
                names0[0], gs0[1], row0, self.n_match_columns
            )

    def _read_rows(self, r0: int, r1: int) -> tuple[list[ProducedRow], int]:
        """Rows ``r0..r1-1`` (file positions) and the next ``#=GS`` offset."""
        name_w = self._name_w
        k = r1 - r0
        seqs = []
        names_field: np.ndarray | None = None
        for s, line_len in self._blocks:
            stride = line_len + 1
            data = self._src.read(s + 2 * r0 * stride, 2 * k * stride)
            if len(data) != 2 * k * stride:
                raise _Irregular
            arr = np.frombuffer(data, np.uint8).reshape(2 * k, stride)
            if data.count(b"\n") != 2 * k:
                raise _Irregular
            _check_lines(arr, line_len)
            seq = arr[0::2]
            _check_names(seq, name_w)
            if names_field is None:
                names_field = seq[:, :name_w]
            elif not np.array_equal(seq[:, :name_w], names_field):
                raise _Irregular
            seqs.append(seq[:, name_w:line_len])
        assert names_field is not None
        mat = np.concatenate(seqs, axis=1)

        region = self._gs_region
        gs_off = self._gs_next - _GS0
        rows = []
        for j in range(k):
            if gs_off > len(region):
                raise _Irregular
            line_end = region.find(b"\n", gs_off)
            if line_end < 0:
                line_end = len(region)
            gs = gs_description(region[gs_off:line_end].strip())
            name = names_field[j].tobytes().rstrip()
            if gs is None or not is_positional(r0 + j, gs[0], name):
                raise _Irregular
            gs_off = line_end + 1
            rows.append(
                produce_hit_row(name, gs[1], mat[j].tobytes(), self.n_match_columns)
            )
        return rows, _GS0 + gs_off

    def next_rows(self, n: int) -> tuple[list[ProducedRow], StreamEnd]:
        pending = [] if self._pending is None else [self._pending]
        r0 = self._next_file_row
        r1 = min(r0 + n - len(pending), self._n_rows)
        rows: list[ProducedRow] = []
        gs_next = self._gs_next
        if r1 > r0:
            rows, gs_next = self._read_rows(r0, r1)
        # Only now that every row was read without irregularity
        self._pending = None
        self._next_file_row = r1
        self._gs_next = gs_next
        rows = pending + rows
        return rows, ("eof" if len(rows) < n else None)


class StoStrideReader(BaseReader):
    """Fixed-stride Stockholm reader; continues with the prefix parse when the file
    does not have the fixed layout."""

    def _open(self) -> None:
        source = self.source
        self._file: BinaryIO | None = open(source.path, "rb", buffering=0)  # noqa: SIM115
        self._src: _MemoryBytes | _FileBytes | None = None
        self._stride: StrideParse | None = None
        self._prefix: PrefixParse | None = None
        self._failed: AlignmentReadError | None = None
        if is_zst(source.path) or source.size < WHOLE_FILE_BELOW_BYTES:
            content = read_maybe_zst(source.path, self._file)
            self._close_file()
            if not content.strip():
                self._set_empty()
                return
            self._src = _MemoryBytes(content)
        else:
            self._src = _FileBytes(self._file, source.size)
        try:
            self._stride = StrideParse(self._src)
        except _Irregular:
            self._fall_back(at_open=True)
            return
        self.query = self._stride.query
        self.n_match_columns = self._stride.n_match_columns
        self._check_query_required()

    def _fall_back(self, *, at_open: bool) -> None:
        """Continues with the prefix parse, after the rows read so far."""
        src = self._src
        assert src is not None
        content = src.buf if isinstance(src, _MemoryBytes) else src.read(0, src.size)
        self._src = None
        self._close_file()
        self._stride = None
        prefix = PrefixParse(content)
        if at_open:
            self.query = prefix.query
            self.n_match_columns = prefix.n_match_columns
            self._check_query_required()
        prefix.skip(self.rows_consumed)
        self._prefix = prefix

    def _produce(self, n: int) -> tuple[list[ProducedRow], StreamEnd]:
        if self._failed is not None:
            raise AlignmentReadError(self._failed.reason, self._failed.detail)
        if self._stride is not None:
            try:
                return self._stride.next_rows(n)
            except _Irregular:
                try:
                    self._fall_back(at_open=False)
                except AlignmentReadError as e:
                    # Every later read raises the same error
                    self._failed = e
                    raise
        assert self._prefix is not None
        return self._prefix.next_rows(n)

    def _close_file(self) -> None:
        f = self.__dict__.get("_file")
        if f is not None:
            f.close()
            self._file = None

    def _release(self) -> None:
        self._close_file()
        self._src = self._stride = self._prefix = None
