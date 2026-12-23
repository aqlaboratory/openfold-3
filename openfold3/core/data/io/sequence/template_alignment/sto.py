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

"""Stockholm (``.sto``/``.sto.zst``) rules and the prefix parse.

The rules below define which rows a Stockholm file has; every reader returns exactly
these rows. The prefix parse (``PrefixParse``) finds the blocks of an in-memory file
and then parses only the lines of the rows read so far; it is the fallback of the
fixed-stride reader (``sto_stride.py``).

Rules (lines are stripped of whitespace at both ends):
- The first line must start with ``# STOCKHOLM`` (else ``BAD_HEADER``) and the last
  non-empty line must be ``//`` (else ``TRUNCATED_FILE``).
- ``#=GS <name> DE <text>`` lines are collected in file order (other ``#=GS``
  features are skipped). Row ``i`` takes the text of ``#=GS`` line ``i``, if that
  line names the row (the query's line may add ``/<start>-<end>`` to its name).
- A block is a run of non-empty lines with at least one sequence line (a line that
  starts with neither ``#`` nor ``//``). Row ``i`` is the concatenation of the ``i``-th
  sequence line of every block, by position; its name is that of block 0.
- Every block has exactly one ``#=GC RF`` line, as wide as the block's first row
  (no RF line at all: ``RF_MISSING``; otherwise ``RF_INCONSISTENT``). ``L`` is the
  number of ``x`` in the concatenated RF line.
- The first row must have its ``#=GS`` line first (else ``GS_ORDER``) and the same
  name in every block (else ``BAD_HEADER``). It is the query if ``detect_query_row``
  says so.
- Hit row ``k`` (and the stream) ends the file early if it is missing from a block,
  is named differently in a block, or its ``#=GS`` line is not in row order:
  ``truncated_at = k``.
"""

from __future__ import annotations

import re

from openfold3.core.data.io.sequence.template_alignment.base import (
    AlignmentErrorReason,
    AlignmentReadError,
    ProducedRow,
    QueryRow,
    StreamEnd,
    decode_text,
    detect_query_row,
    make_query_row,
    row_defect,
)

STOCKHOLM_HEADER = b"# STOCKHOLM"
TERMINATOR = b"//"

# Whitespace stripped by bytes.strip(), apart from the line break
_WS = b" \t\r\x0b\x0c"
_RANGE_TAIL = re.compile(rb"/[0-9]+-[0-9]+")
# The line after this line break is blank
_BLANK_LINE_AFTER = re.compile(rb"\n(?=[ \t\r\x0b\x0c]*(?:\n|\Z))")
# The line after this line break is a sequence line
_SEQUENCE_LINE_AFTER = re.compile(rb"\n[ \t\r\x0b\x0c]*(?:[^#/ \t\r\x0b\x0c\n]|/(?!/))")


# ---------------------------------------------------------------------------
# Line rules (shared by every Stockholm reader)
# ---------------------------------------------------------------------------


def is_sequence_line(line: bytes) -> bool:
    """Whether a stripped, non-empty line is a sequence line."""
    return not line.startswith(b"#") and not line.startswith(TERMINATOR)


def gs_description(line: bytes) -> tuple[bytes, bytes] | None:
    """``(name, text)`` of a stripped ``#=GS <name> DE <text>`` line, else None."""
    if not line.startswith(b"#=GS"):
        return None
    cols = line.split(maxsplit=3)
    if len(cols) < 3 or cols[0] != b"#=GS" or cols[2] != b"DE":
        return None
    return cols[1], cols[3] if len(cols) == 4 else b""


def rf_chunk(line: bytes) -> bytes | None:
    """The annotation of a stripped ``#=GC RF`` line, else None."""
    if not line.startswith(b"#=GC"):
        return None
    cols = line.split(maxsplit=2)
    if len(cols) < 2 or cols[0] != b"#=GC" or cols[1] != b"RF":
        return None
    return cols[2] if len(cols) == 3 else b""


def is_positional(i: int, gs_name: bytes, row_name: bytes) -> bool:
    """Whether ``#=GS`` line ``i`` (0-based, all rows) names row ``i``."""
    if gs_name == row_name:
        return True
    return (
        i == 0
        and gs_name.startswith(row_name + b"/")
        and _RANGE_TAIL.fullmatch(gs_name, len(row_name)) is not None
    )


def produce_hit_row(
    name: bytes, description: bytes, row: bytes, n_match_columns: int
) -> ProducedRow:
    """A Stockholm hit row from its name, ``DE`` text and row (with its ``.``)."""
    aligned = row.replace(b".", b"")
    return (
        decode_text(name),
        decode_text(description),
        aligned,
        row_defect(aligned, n_match_columns),
    )


def classify_first_row(
    name: bytes, row: bytes, gs_line: tuple[bytes, bytes] | None, rf: bytes
) -> tuple[QueryRow | None, int]:
    """The query row (or None) and ``L``, after the first-row rules shared by every
    Stockholm reader.

    Raises:
        AlignmentReadError: ``GS_ORDER`` if the first ``#=GS`` line does not name the
            first row; ``QUERY_LENGTH`` for a bad query row or ``L == 0``.
    """
    if gs_line is None or not is_positional(0, gs_line[0], name):
        raise AlignmentReadError(
            AlignmentErrorReason.GS_ORDER,
            f"the first '#=GS ... DE' line does not name the first row "
            f"{decode_text(name)!r}",
        )
    n_match_columns = rf.count(b"x")
    name_text = decode_text(name)
    header = f"{name_text} {decode_text(gs_line[1])}".strip()
    if detect_query_row(name_text, header):
        return make_query_row(name_text, row, n_match_columns), n_match_columns
    if n_match_columns == 0:
        raise AlignmentReadError(
            AlignmentErrorReason.QUERY_LENGTH, "alignment has no match columns"
        )
    return None, n_match_columns


def check_rf_lines(rf_lines: list[list[bytes]], row0_chunks: list[bytes]) -> bytes:
    """The concatenated RF line, after the per-block RF rules.

    Args:
        rf_lines: per block, the RF annotations found in it.
        row0_chunks: per block, the chunk of the first row.
    """
    counts = [len(found) for found in rf_lines]
    if all(c == 0 for c in counts):
        raise AlignmentReadError(
            AlignmentErrorReason.RF_MISSING, "no '#=GC RF' line in any block"
        )
    for b, c in enumerate(counts):
        if c != 1:
            raise AlignmentReadError(
                AlignmentErrorReason.RF_INCONSISTENT,
                f"block {b} has {c} '#=GC RF' lines",
            )
    for b, (found, chunk) in enumerate(zip(rf_lines, row0_chunks)):
        if len(found[0]) != len(chunk):
            raise AlignmentReadError(
                AlignmentErrorReason.RF_INCONSISTENT,
                f"block {b}: RF line has {len(found[0])} columns, the first row "
                f"{len(chunk)}",
            )
    return b"".join(found[0] for found in rf_lines)


def check_header_and_terminator(first_line: bytes, last_line: bytes) -> None:
    if not first_line.startswith(STOCKHOLM_HEADER):
        raise AlignmentReadError(
            AlignmentErrorReason.BAD_HEADER, "file does not start with '# STOCKHOLM'"
        )
    if last_line != TERMINATOR:
        raise AlignmentReadError(
            AlignmentErrorReason.TRUNCATED_FILE, "file does not end with '//'"
        )


def check_first_row_names(names: list[bytes]) -> None:
    if any(n != names[0] for n in names[1:]):
        raise AlignmentReadError(
            AlignmentErrorReason.BAD_HEADER,
            f"the first row {decode_text(names[0])!r} is named differently across "
            "blocks",
        )


# ---------------------------------------------------------------------------
# Prefix parse
# ---------------------------------------------------------------------------


def _line_end(buf: bytes, start: int, end: int) -> int:
    nl = buf.find(b"\n", start, end)
    return end if nl < 0 else nl


def _segments(buf: bytes) -> list[tuple[int, int]]:
    """``(start, end)`` of every run of non-blank lines (``end`` excluded)."""
    segments = []
    start: int | None = 0
    for m in _BLANK_LINE_AFTER.finditer(buf):
        p = m.start()
        if start is not None and start < p:
            segments.append((start, p))
        blank_end = buf.find(b"\n", p + 1)
        start = None if blank_end < 0 else blank_end + 1
    if start is not None and start < len(buf):
        segments.append((start, len(buf)))
    return segments


def _first_sequence_line(buf: bytes, start: int, end: int) -> int | None:
    """Start offset of the first sequence line of a segment, or None."""
    first = buf[start : _line_end(buf, start, end)].strip()
    if first and is_sequence_line(first):
        return start
    m = _SEQUENCE_LINE_AFTER.search(buf, start, end)
    return None if m is None else m.start() + 1


def _rf_lines(buf: bytes, start: int, end: int) -> list[bytes]:
    """The RF annotations of the ``#=GC RF`` lines in a segment."""
    found: list[bytes] = []
    pos = start
    while True:
        hit = buf.find(b"#=GC", pos, end)
        if hit < 0:
            return found
        line_start = buf.rfind(b"\n", start, hit) + 1 or start
        line_end = _line_end(buf, hit, end)
        if not buf[line_start:hit].strip():
            rf = rf_chunk(buf[line_start:line_end].strip())
            if rf is not None:
                found.append(rf)
        pos = line_end


def _next_sequence_line(
    buf: bytes, pos: int, end: int
) -> tuple[bytes, bytes, int] | None:
    """``(name, chunk, next_pos)`` of the next sequence line from ``pos``, or None."""
    while pos < end:
        line_end = _line_end(buf, pos, end)
        line = buf[pos:line_end].strip()
        pos = line_end + 1
        if line and is_sequence_line(line):
            parts = line.split(maxsplit=1)
            return parts[0], parts[1] if len(parts) == 2 else b"", pos
    return None


def _next_gs_line(buf: bytes, pos: int) -> tuple[tuple[bytes, bytes], int] | None:
    """The next ``#=GS ... DE`` line from ``pos``: ``((name, text), next_pos)``."""
    while True:
        hit = buf.find(b"#=GS", pos)
        if hit < 0:
            return None
        line_start = buf.rfind(b"\n", 0, hit) + 1
        line_end = _line_end(buf, hit, len(buf))
        pos = line_end
        if buf[line_start:hit].strip():
            continue
        gs = gs_description(buf[line_start:line_end].strip())
        if gs is not None:
            return gs, line_end


class PrefixParse:
    """Prefix parse of a Stockholm file in memory.

    Finds the blocks, RF lines and the first row at construction; afterwards parses
    only the lines of the rows read: it keeps the offset of the next ``#=GS`` line
    and, per block, of the next line to read and of the block end.
    """

    def __init__(self, buf: bytes) -> None:
        self._buf = buf
        first_line = buf[: _line_end(buf, 0, len(buf))].strip()
        tail = buf.rstrip(_WS + b"\n")
        last_line = tail[tail.rfind(b"\n") + 1 :].strip()
        check_header_and_terminator(first_line, last_line)

        blocks = []
        for start, end in _segments(buf):
            first = _first_sequence_line(buf, start, end)
            if first is not None:
                blocks.append((start, first, end))
        self.n_blocks = len(blocks)
        self.query: QueryRow | None = None
        self.n_match_columns: int | None = None
        self._pending: ProducedRow | None = None
        self._ended = not blocks
        if not blocks:
            return

        row0 = []
        for _, first, end in blocks:
            found = _next_sequence_line(buf, first, end)
            assert found is not None
            row0.append(found)
        rf = check_rf_lines(
            [_rf_lines(buf, start, end) for start, _, end in blocks],
            [chunk for _, chunk, _ in row0],
        )
        gs0 = _next_gs_line(buf, 0)
        name0 = row0[0][0]
        row = b"".join(chunk for _, chunk, _ in row0)
        self.query, n_match_columns = classify_first_row(
            name0, row, None if gs0 is None else gs0[0], rf
        )
        self.n_match_columns = n_match_columns
        check_first_row_names([name for name, _, _ in row0])
        assert gs0 is not None
        self._block_ends = [end for _, _, end in blocks]
        self._cursors = [next_pos for _, _, next_pos in row0]
        self._gs_next = gs0[1]
        self._next_file_row = 1
        if self.query is None:
            # The first row is the first hit
            self._pending = produce_hit_row(name0, gs0[0][1], row, n_match_columns)

    def next_rows(self, n: int) -> tuple[list[ProducedRow], StreamEnd]:
        rows: list[ProducedRow] = []
        if self._pending is not None:
            rows.append(self._pending)
            self._pending = None
        if self._ended:
            return rows, ("eof" if len(rows) < n else None)
        buf = self._buf
        L = self.n_match_columns
        assert L is not None
        while len(rows) < n:
            i = self._next_file_row
            found = _next_sequence_line(buf, self._cursors[0], self._block_ends[0])
            if found is None:
                self._ended = True
                return rows, "eof"
            name, chunk, next0 = found
            chunks = [chunk]
            cursors = [next0]
            for b in range(1, self.n_blocks):
                found = _next_sequence_line(buf, self._cursors[b], self._block_ends[b])
                if found is None or found[0] != name:
                    self._ended = True
                    return rows, "truncated"
                chunks.append(found[1])
                cursors.append(found[2])
            gs = _next_gs_line(buf, self._gs_next)
            if gs is None or not is_positional(i, gs[0][0], name):
                self._ended = True
                return rows, "truncated"
            self._cursors = cursors
            self._gs_next = gs[1]
            self._next_file_row = i + 1
            rows.append(produce_hit_row(name, gs[0][1], b"".join(chunks), L))
        return rows, None

    def skip(self, n: int) -> None:
        """Skips ``n`` hit rows (to continue after rows read by another parse)."""
        while n > 0:
            rows, end = self.next_rows(min(n, 4096))
            n -= len(rows)
            if end is not None:
                return
