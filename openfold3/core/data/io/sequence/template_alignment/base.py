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

"""Shared types and rules of the template alignment readers.

A template alignment is hmmsearch/hmmalign output against pdb_seqres: an optional
query row, then one row per hit. Every reader returns the rows the Stockholm rules in
``sto.py`` define, for any read schedule: in file order, without the query row (only
the first row can be one), malformed rows with ``HitRow.defect`` set. File-level
problems raise ``AlignmentReadError`` at open. ``read(n)`` returns fewer than ``n``
rows only at the end of the stream. Which hits are usable is the hit filter's call.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol

#: Version of the row semantics. A PDB alignment store records the version it was
#: built with, and a store built with another version is rejected.
READER_VERSION = 1

#: File written next to an empty alignment by the alignment pipeline when the search
#: found no hits (``scripts/snakemake_msa/MSA_Snakefile``).
EMPTY_ALIGNMENT_MARKER = "EMPTY_TEMPLATE_OK"


class AlignmentErrorReason(StrEnum):
    """Why an alignment, or one of its rows, could not be read."""

    # File-level, raised as AlignmentReadError
    UNSUPPORTED_SUFFIX = "unsupported_suffix"
    RELATIVE_KEY = "relative_key"
    DECOMPRESS = "decompress"
    ZSTD_UNAVAILABLE = "zstd_unavailable"
    BAD_HEADER = "bad_header"
    TRUNCATED_FILE = "truncated_file"
    RF_MISSING = "rf_missing"
    RF_INCONSISTENT = "rf_inconsistent"
    QUERY_LENGTH = "query_length"
    NO_QUERY_ROW = "no_query_row"
    EMPTY_UNMARKED = "empty_unmarked"
    STORE_ENTRY = "store_entry"
    INTERNAL = "internal"
    # Raised when the first #=GS line is not in row order; for a later row it is only
    # the cause of a truncation and never raised
    GS_ORDER = "gs_order"
    # Row defects: carried in HitRow.defect, never raised
    BAD_ALPHABET = "bad_alphabet"
    MATCH_COUNT = "match_count"
    EMPTY_RECORD = "empty_record"


class AlignmentReadError(Exception):
    """A template alignment that cannot be read, with the reason and a detail text.

    Both are kept in ``args``, so the error survives pickling.
    """

    def __init__(self, reason: AlignmentErrorReason, detail: str = "") -> None:
        super().__init__(reason, detail)
        self.reason = reason
        self.detail = detail

    def __str__(self) -> str:
        if self.detail:
            return f"{self.reason.value}: {self.detail}"
        return self.reason.value


@dataclass(frozen=True, slots=True)
class AlignmentSource:
    """Where an alignment is read from.

    Attributes:
        kind (Literal["file", "sqlite"]):
            A raw alignment file, or an entry of a PDB alignment store.
        path (Path):
            The alignment file, or the store file.
        key (str | None):
            The store key (representative ID); None for a file.
        size (int):
            Size of the file (for a store: of the store file) when it was found.
    """

    kind: Literal["file", "sqlite"]
    path: Path
    key: str | None
    size: int

    @classmethod
    def from_file(cls, path: Path) -> AlignmentSource:
        """Source for a file (one ``stat`` call)."""
        return cls("file", Path(path), None, os.stat(path).st_size)


@dataclass(frozen=True, slots=True)
class QueryRow:
    """The query row of an alignment.

    Attributes:
        name (str):
            Name of the row, e.g. ``"7bv2_A"`` or ``"query"``.
        sequence (str):
            The row without ``.`` and ``-``, uppercased. Residues in insert columns are
            included, so ``len(sequence) == n_match_columns``.
        n_match_columns (int):
            Number of match columns ``L`` of the alignment.
    """

    name: str
    sequence: str
    n_match_columns: int


@dataclass(frozen=True, slots=True)
class HitRow:
    """One hit row.

    Attributes:
        row_index (int):
            1-based position among the hit rows, in file order.
        name (str):
            Row name, e.g. ``"7bv1_A/2-951"`` (UTF-8, undecodable bytes replaced).
        description (str):
            Stockholm: the ``DE`` text of the row's ``#=GS`` line (``""`` if none).
            A3M: the header after the name and the character following it.
        aligned (bytes):
            The row in A3M form: ``.`` removed; uppercase letters and ``-`` are match
            columns, lowercase letters are insertions.
        defect (AlignmentErrorReason | None):
            ``BAD_ALPHABET``, ``MATCH_COUNT`` or ``EMPTY_RECORD`` for a malformed row,
            else None. Without a defect, ``aligned`` has exactly ``L`` match columns.
    """

    row_index: int
    name: str
    description: str
    aligned: bytes
    defect: AlignmentErrorReason | None = None


@dataclass(frozen=True, slots=True)
class AlignmentReaderSettings:
    """How alignments are read.

    Attributes:
        require_query (bool):
            Raise ``NO_QUERY_ROW`` for an alignment without a query row (training).
        empty_requires_marker (bool):
            An empty alignment (its content, after decompression, is empty or
            whitespace only) is accepted only if the ``EMPTY_TEMPLATE_OK`` marker is
            next to it; otherwise it raises ``EMPTY_UNMARKED`` (training). If False,
            an empty alignment has no hits.
    """

    require_query: bool = False
    empty_requires_marker: bool = False


class AlignmentReader(Protocol):
    """Incremental reader of the hit rows of one alignment.

    ``rows_consumed`` counts the hit rows returned so far; ``exhausted`` is whether the
    stream has ended; ``truncated_at`` is the ``row_index`` of the first row that does
    not exist because the file is structurally broken from there on, else None.
    """

    rows_consumed: int
    exhausted: bool
    truncated_at: int | None

    @property
    def source(self) -> AlignmentSource: ...

    @property
    def query(self) -> QueryRow | None: ...

    @property
    def n_match_columns(self) -> int | None: ...

    def read(self, n: int) -> list[HitRow]: ...


# ---------------------------------------------------------------------------
# Row rules
# ---------------------------------------------------------------------------

_UPPER = bytes(range(ord("A"), ord("Z") + 1))
_LOWER = bytes(range(ord("a"), ord("z") + 1))
_LETTERS_DASH = _UPPER + _LOWER + b"-"


def row_defect(aligned: bytes, n_match_columns: int) -> AlignmentErrorReason | None:
    """The defect of a hit row in A3M form, or None if it is well formed."""
    if aligned.translate(None, _LETTERS_DASH):
        return AlignmentErrorReason.BAD_ALPHABET
    if len(aligned.translate(None, _LOWER)) != n_match_columns:
        return AlignmentErrorReason.MATCH_COUNT
    return None


def match_count(aligned: bytes) -> int:
    """Number of match columns of a row in A3M form (uppercase and ``-``)."""
    return len(aligned.translate(None, _LOWER))


def make_query_row(name: str, row: bytes, n_match_columns: int) -> QueryRow:
    """The query row from its row as in the file (``.`` allowed), checked against ``L``.

    Raises:
        AlignmentReadError: ``QUERY_LENGTH`` if ``L`` is 0, the row is malformed, or
            its sequence length or match count differs from ``L``.
    """
    aligned = row.replace(b".", b"")
    if n_match_columns <= 0:
        raise AlignmentReadError(
            AlignmentErrorReason.QUERY_LENGTH, "alignment has no match columns"
        )
    defect = row_defect(aligned, n_match_columns)
    if defect is not None:
        raise AlignmentReadError(
            AlignmentErrorReason.QUERY_LENGTH,
            f"query row {name!r} is malformed ({defect.value})",
        )
    sequence = aligned.translate(None, b"-").upper().decode("ascii")
    if len(sequence) != n_match_columns:
        raise AlignmentReadError(
            AlignmentErrorReason.QUERY_LENGTH,
            f"query row {name!r} has {len(sequence)} residues for "
            f"{n_match_columns} match columns",
        )
    return QueryRow(name, sequence, n_match_columns)


# Hit-row grammar: name "<pdb_id>_<chain_id>/<start>-<end>" (e.g. "7bv1_A/2-951"),
# and a "length:<N>" token in the description. The template hit filter parses the
# groups.
_RANGE_SUFFIX = re.compile(r"/[0-9]+-[0-9]+\Z")
HIT_NAME = re.compile(
    r"(?P<pdb_id>[0-9a-z]{4,})_(?P<chain_id>[0-9A-Za-z]+)"
    r"/(?P<start>[0-9]+)-(?P<end>[0-9]+)"
)
LENGTH_TOKEN = re.compile(r"(?:^|\s)length:(?P<n>[0-9]+)(?=\s|$)")


def hit_grammar_matches(name: str, description: str) -> bool:
    """Whether a row name and description have the template hit form.

    The name must be ``<pdb_id>_<chain_id>/<start>-<end>`` and the description must
    contain a ``length:<N>`` token.
    """
    return (
        HIT_NAME.fullmatch(name) is not None
        and LENGTH_TOKEN.search(description) is not None
    )


def detect_query_row(name: str, header: str) -> bool:
    """Whether the first row of an alignment is the query row.

    It is iff its name has no ``/<start>-<end>`` suffix and its header does not have
    the hit form (``hit_grammar_matches``). Sequences are never compared.
    """
    if _RANGE_SUFFIX.search(name) is not None:
        return False
    parts = header.split(maxsplit=1)
    token = parts[0] if parts else ""
    rest = parts[1] if len(parts) > 1 else ""
    return not hit_grammar_matches(token, rest)


def decode_text(raw: bytes) -> str:
    """Names and descriptions: UTF-8, undecodable bytes replaced."""
    return raw.decode("utf-8", "replace")


# ---------------------------------------------------------------------------
# Format check for user-supplied alignments
# ---------------------------------------------------------------------------

# Hit rows the format check reads
_SNIFF_ROWS = 32

_FORMAT_MESSAGE = (
    "{path}: template alignments must be hmmsearch/hmmalign output against "
    "pdb_seqres: hit names 'pdbid_chain/start-end', descriptions containing "
    "'length:N' (e.g. 'mol:protein length:178'), and for .sto a '#=GC RF' line with "
    "'#=GS ... DE' lines in row order. See docs/source/template_how_to.md. ({reason})"
)


def sniff_template_alignment_format(
    source: AlignmentSource, *, settings: AlignmentReaderSettings
) -> None:
    """Checks that a user-supplied alignment has the expected format.

    Reads the first ``_SNIFF_ROWS`` hit rows. An empty file passes; rows with a
    defect are skipped (the filter drops them one by one).

    Raises:
        ValueError: if the file cannot be opened, ends early within these rows, or
            one of them does not have the hit form.
    """
    # Imported here: the package imports this module
    from openfold3.core.data.io.sequence.template_alignment import (
        open_alignment_reader,
    )

    try:
        with open_alignment_reader(source, settings=settings) as reader:
            rows = reader.read(_SNIFF_ROWS)
            truncated_at = reader.truncated_at
    except AlignmentReadError as e:
        raise ValueError(_FORMAT_MESSAGE.format(path=source.path, reason=e)) from e

    if truncated_at is not None and truncated_at <= _SNIFF_ROWS:
        reason = (
            f"rows end at hit row {truncated_at}: a row is missing from a block, "
            "named differently across blocks, or its '#=GS' line is out of order"
        )
        raise ValueError(_FORMAT_MESSAGE.format(path=source.path, reason=reason))
    for row in rows:
        if row.defect is None and not hit_grammar_matches(row.name, row.description):
            header = f"{row.name} {row.description}".strip()
            reason = f"hit row {row.row_index} {header!r} has no hit form"
            raise ValueError(_FORMAT_MESSAGE.format(path=source.path, reason=reason))


# ---------------------------------------------------------------------------
# Reader base class
# ---------------------------------------------------------------------------


#: A hit row as a reader backend produces it, ``(name, description, aligned,
#: defect)``; ``BaseReader.read`` adds the row index
ProducedRow = tuple[str, str, bytes, AlignmentErrorReason | None]

#: How a backend's stream ended: None (more rows may follow), "eof" or "truncated"
StreamEnd = Literal["eof", "truncated"] | None


class BaseReader:
    """Common machinery of the readers: counters, batching and empty files.

    Subclasses implement:
    - ``_open()``: load the source, parse what precedes the hit rows (raising
      file-level errors), set ``query`` and ``n_match_columns`` (or call
      ``_set_empty``).
    - ``_produce(n)``: the next ``n`` rows, or fewer with a stream end.
    - ``_release()``.
    """

    def __init__(
        self, source: AlignmentSource, *, settings: AlignmentReaderSettings
    ) -> None:
        self.source = source
        self._settings = settings
        self.query: QueryRow | None = None
        self.n_match_columns: int | None = None
        self.rows_consumed = 0
        self.exhausted = False
        self.truncated_at: int | None = None
        self._closed = False
        self.empty_file = False
        try:
            self._open()
        except BaseException:
            self.close()
            raise

    # --- subclass hooks ------------------------------------------------------

    def _open(self) -> None:
        raise NotImplementedError

    def _produce(self, n: int) -> tuple[list[ProducedRow], StreamEnd]:
        raise NotImplementedError

    def _release(self) -> None:
        pass

    # --- helpers for subclasses ----------------------------------------------

    def _set_empty(self) -> None:
        """The empty-file rule, for (decompressed) content that is whitespace only."""
        if self._settings.empty_requires_marker:
            marker = self.source.path.parent / EMPTY_ALIGNMENT_MARKER
            if not marker.exists():
                raise AlignmentReadError(
                    AlignmentErrorReason.EMPTY_UNMARKED,
                    f"{self.source.path} is empty and has no "
                    f"{EMPTY_ALIGNMENT_MARKER} marker next to it",
                )
        self.empty_file = True
        self.exhausted = True

    def _check_query_required(self) -> None:
        if self._settings.require_query and self.query is None:
            raise AlignmentReadError(
                AlignmentErrorReason.NO_QUERY_ROW,
                f"{self.source.path}: the first row is not a query row",
            )

    # --- AlignmentReader ------------------------------------------------------

    def read(self, n: int) -> list[HitRow]:
        """The next at most ``n`` hit rows, in file order."""
        if self._closed:
            raise ValueError(f"{type(self).__name__} is closed")
        if n <= 0 or self.exhausted:
            return []
        rows, end = self._produce(n)
        first = self.rows_consumed + 1
        self.rows_consumed += len(rows)
        if end is not None:
            self.exhausted = True
            if end == "truncated":
                self.truncated_at = self.rows_consumed + 1
        return [HitRow(first + i, *row) for i, row in enumerate(rows)]

    def close(self) -> None:
        """Releases file handles and buffers."""
        if not self._closed:
            self._closed = True
            self._release()

    def __enter__(self) -> BaseReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
