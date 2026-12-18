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

"""A3M (``.a3m``/``.a3m.zst``) reader.

Records are read as a stream, only as far as the rows requested. Rules (every line is
stripped of whitespace at both ends):
- Lines before the first line starting with ``>`` are ignored.
- A record is a ``>`` line and the lines up to the next ``>`` line, which may wrap
  the sequence over several lines; empty lines add nothing.
- The header is the ``>`` line without its ``>``; ``name`` is its first
  whitespace-separated token, and ``description`` the rest after the name and the
  character following it (not stripped further).
- ``aligned`` is the sequence with ``.`` removed. ``L`` is the match count of the
  first record, whether it is the query or the first hit.
- A record without sequence is yielded with the defect ``EMPTY_RECORD``.
"""

from __future__ import annotations

from typing import BinaryIO

from openfold3.core.data.io.sequence.template_alignment.base import (
    AlignmentErrorReason,
    AlignmentReadError,
    BaseReader,
    ProducedRow,
    StreamEnd,
    decode_text,
    detect_query_row,
    make_query_row,
    match_count,
    row_defect,
)
from openfold3.core.data.io.sequence.template_alignment.compression import (
    open_maybe_zst_stream,
    stream_errors,
)


def _split_header(header_line: bytes) -> tuple[str, str]:
    """``(name, description)`` of a stripped ``>`` line."""
    header = header_line[1:]
    parts = header.split(maxsplit=1)
    name = parts[0] if parts else b""
    lead = len(header) - len(header.lstrip())
    description = header[lead + len(name) + 1 :]
    return decode_text(name), decode_text(description)


class A3mReader(BaseReader):
    """Streaming A3M reader."""

    def _open(self) -> None:
        self._raw: BinaryIO = open(self.source.path, "rb", buffering=0)  # noqa: SIM115
        self._stream = open_maybe_zst_stream(self.source.path, self._raw)
        # Raised by a corrupt or truncated .zst stream
        self._stream_errors = stream_errors()
        # Stripped '>' line read ahead
        self._next_header: bytes | None = None
        self._first_hit: ProducedRow | None = None

        found_text = self._find_first_header()
        first = self._next_record()
        if first is None:
            if not found_text:
                self._set_empty()
                return
            raise AlignmentReadError(
                AlignmentErrorReason.BAD_HEADER,
                f"{self.source.path} has text but no '>' line",
            )

        header_line, sequence = first
        name, description = _split_header(header_line)
        header = decode_text(header_line[1:])
        aligned = sequence.replace(b".", b"")
        if detect_query_row(name, header):
            self.query = make_query_row(name, sequence, match_count(aligned))
            self.n_match_columns = self.query.n_match_columns
        else:
            n_match_columns = match_count(aligned)
            if n_match_columns == 0 or row_defect(aligned, n_match_columns) is not None:
                raise AlignmentReadError(
                    AlignmentErrorReason.QUERY_LENGTH,
                    f"the first row {name!r} is malformed, so the number of match "
                    "columns is unknown",
                )
            self.n_match_columns = n_match_columns
            self._first_hit = (name, description, aligned, None)
        self._check_query_required()

    # --- stream ---------------------------------------------------------------

    def _readline(self) -> bytes:
        try:
            return self._stream.readline()
        except self._stream_errors as e:
            raise AlignmentReadError(AlignmentErrorReason.DECOMPRESS, str(e)) from e

    def _find_first_header(self) -> bool:
        """Skips lines up to the first ``>`` line. Returns whether any non-blank
        text was seen."""
        seen_text = False
        while True:
            line = self._readline()
            if not line:
                return seen_text
            stripped = line.strip()
            if stripped:
                seen_text = True
            if stripped.startswith(b">"):
                self._next_header = stripped
                return True

    def _next_record(self) -> tuple[bytes, bytes] | None:
        """``(header_line, sequence)`` of the next record, or None."""
        if self._next_header is None:
            return None
        header_line = self._next_header
        self._next_header = None
        parts = []
        while True:
            line = self._readline()
            if not line:
                break
            stripped = line.strip()
            if stripped.startswith(b">"):
                self._next_header = stripped
                break
            parts.append(stripped)
        return header_line, b"".join(parts)

    # --- rows -------------------------------------------------------------------

    def _produce(self, n: int) -> tuple[list[ProducedRow], StreamEnd]:
        rows: list[ProducedRow] = []
        if self._first_hit is not None:
            rows.append(self._first_hit)
            self._first_hit = None
        n_match_columns = self.n_match_columns
        assert n_match_columns is not None
        while len(rows) < n:
            record = self._next_record()
            if record is None:
                return rows, "eof"
            header_line, sequence = record
            name, description = _split_header(header_line)
            aligned = sequence.replace(b".", b"")
            defect = (
                row_defect(aligned, n_match_columns)
                if aligned
                else AlignmentErrorReason.EMPTY_RECORD
            )
            rows.append((name, description, aligned, defect))
        return rows, None

    def _release(self) -> None:
        # The .zst stream does not close the file it reads
        for name in ("_stream", "_raw"):
            f = self.__dict__.get(name)
            if f is not None:
                f.close()
