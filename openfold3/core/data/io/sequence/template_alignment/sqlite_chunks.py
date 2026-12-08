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

"""The PDB alignment store: template alignments of PDB chains in one SQLite file.

Built once by ``scripts/data_preprocessing/convert_template_alignments.py`` from the
raw ``hmm_output.sto`` files, parsed with the fixed-stride Stockholm reader, so the
store's rows are exactly the rows of the raw files. Reading a depth of ``D`` rows
costs one header lookup and ``ceil(D / 256)`` chunk lookups, with no text parsing.

Layout (one ``kv`` table, see ``primitives/caches/sqlite_kv.py``; 64 KiB pages):
- ``__meta__``: uncompressed UTF-8 JSON with the format and reader versions, the
  build date and the root of the alignments. Readers ignore other keys (stores built
  earlier have more).
- ``<rep>|h``: the entry's header, zstd-compressed JSON: ``status``, ``query``
  (``name``, ``sequence``) or null, ``L``, ``n_rows``, ``truncated_at``, and for
  ``ERROR`` the ``reason`` and ``detail``. Readers ignore other keys.
- ``<rep>|<i:05d>``: chunk ``i`` of at most 256 hit rows (zstd): ``n`` and the byte
  lengths of the names and descriptions, the names and descriptions (UTF-8,
  ``\\n``-joined), one flag byte per row (low bits: defect code; bit 7 is ignored,
  stores built earlier set it for a diagnostic), the ``uint32`` end offset of every
  row and the concatenated ``aligned`` bytes.

Entry statuses: ``OK``; ``EMPTY_OK`` (empty file with the ``EMPTY_TEMPLATE_OK``
marker: no hits); ``EMPTY_UNMARKED`` (empty file without the marker:
``AlignmentReadError(EMPTY_UNMARKED)`` in training); ``ERROR`` (the file could not be
read: ``AlignmentReadError(STORE_ENTRY, "<reason>: <detail>")``). A representative
without an alignment file has no entry.
"""

from __future__ import annotations

import json
import os
import sqlite3
import struct
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from openfold3.core.data.io.sequence.template_alignment.base import (
    READER_VERSION,
    AlignmentErrorReason,
    AlignmentReadError,
    AlignmentReaderSettings,
    AlignmentSource,
    BaseReader,
    HitRow,
    ProducedRow,
    QueryRow,
    StreamEnd,
)
from openfold3.core.data.io.sequence.template_alignment.compression import (
    compress_record,
    decompress_record,
    zstd_available,
)
from openfold3.core.data.io.sequence.template_alignment.sto_stride import (
    StoStrideReader,
)
from openfold3.core.data.primitives.caches.sqlite_kv import (
    ReadOnlySQLite,
    write_sqlite_kv,
)

STORE_FORMAT = "of3-template-alignment-store"
STORE_FORMAT_VERSION = 1
CHUNK_ROWS = 256
STORE_PAGE_SIZE = 65536
META_KEY = "__meta__"
CONVERTER = "scripts/data_preprocessing/convert_template_alignments.py"

#: Settings the converter parses with (those of every training dataset)
CONVERTER_SETTINGS = AlignmentReaderSettings(
    require_query=True, empty_requires_marker=True
)

_CHUNK_HEAD = struct.Struct("<III")
# Bit 7 of a row's flag byte is ignored (a diagnostic in stores built earlier)
_DEFECT_MASK = 0x7F
_DEFECT_CODES = {
    None: 0,
    AlignmentErrorReason.BAD_ALPHABET: 1,
    AlignmentErrorReason.MATCH_COUNT: 2,
    AlignmentErrorReason.EMPTY_RECORD: 3,
}
_DEFECTS = {code: defect for defect, code in _DEFECT_CODES.items()}


class EntryStatus(StrEnum):
    OK = "OK"
    EMPTY_OK = "EMPTY_OK"
    EMPTY_UNMARKED = "EMPTY_UNMARKED"
    ERROR = "ERROR"


class AlignmentStoreVersionError(ValueError):
    """A file that is not a PDB alignment store this code can read."""


def header_key(rep: str) -> str:
    return f"{rep}|h"


def chunk_key(rep: str, index: int) -> str:
    return f"{rep}|{index:05d}"


# ---------------------------------------------------------------------------
# Record codec
# ---------------------------------------------------------------------------


def encode_chunk(rows: Sequence[HitRow]) -> bytes:
    """One chunk record (compressed) of consecutive hit rows."""
    names = "\n".join(r.name for r in rows).encode("utf-8")
    descriptions = "\n".join(r.description for r in rows).encode("utf-8")
    flags = bytes(_DEFECT_CODES[r.defect] for r in rows)
    ends = np.cumsum([len(r.aligned) for r in rows], dtype=np.int64)
    payload = b"".join(
        [
            _CHUNK_HEAD.pack(len(rows), len(names), len(descriptions)),
            names,
            descriptions,
            flags,
            ends.astype("<u4").tobytes(),
            *(r.aligned for r in rows),
        ]
    )
    return compress_record(payload)


@dataclass(frozen=True, slots=True)
class DecodedChunk:
    names: list[str]
    descriptions: list[str]
    flags: bytes
    aligned: list[bytes]


def decode_chunk(data: bytes) -> DecodedChunk:
    payload = decompress_record(data)
    n, len_names, len_descriptions = _CHUNK_HEAD.unpack_from(payload)
    pos = _CHUNK_HEAD.size
    names = payload[pos : pos + len_names].decode("utf-8").split("\n")
    pos += len_names
    descriptions = payload[pos : pos + len_descriptions].decode("utf-8").split("\n")
    pos += len_descriptions
    flags = payload[pos : pos + n]
    pos += n
    ends = np.frombuffer(payload, dtype="<u4", count=n, offset=pos).tolist()
    pos += 4 * n
    starts = [0, *ends[:-1]]
    aligned = [payload[pos + s : pos + e] for s, e in zip(starts, ends)]
    if len(names) != n or len(descriptions) != n:
        raise AlignmentReadError(
            AlignmentErrorReason.INTERNAL, "chunk record has inconsistent row counts"
        )
    return DecodedChunk(names, descriptions, flags, aligned)


def _encode_header(header: Mapping[str, Any]) -> bytes:
    return compress_record(json.dumps(header, separators=(",", ":")).encode("utf-8"))


def _decode_header(data: bytes) -> dict[str, Any]:
    header: dict[str, Any] = json.loads(decompress_record(data))
    return header


#: The records of one representative's entry, ready to be written
StoreEntry = list[tuple[str, bytes]]


def _status_entry(key: str, status: EntryStatus, **extra: Any) -> StoreEntry:
    header = {
        "status": status.value,
        "query": None,
        "L": None,
        "n_rows": 0,
        "truncated_at": None,
        **extra,
    }
    return [(header_key(key), _encode_header(header))]


def encode_store_entry(key: str, path: Path) -> StoreEntry:
    """Parses one raw ``.sto`` file and encodes its entry.

    An empty file becomes ``EMPTY_OK`` or ``EMPTY_UNMARKED``, a file that cannot be
    read ``ERROR``; otherwise every row is stored with its defect flag, up to
    ``truncated_at``.
    """
    _check_key(key)
    try:
        with StoStrideReader(
            AlignmentSource.from_file(path), settings=CONVERTER_SETTINGS
        ) as reader:
            if reader.empty_file:
                return _status_entry(key, EntryStatus.EMPTY_OK)
            rows: list[HitRow] = []
            while not reader.exhausted:
                rows += reader.read(CHUNK_ROWS)
            query = reader.query
            truncated_at = reader.truncated_at
    except AlignmentReadError as e:
        if e.reason == AlignmentErrorReason.EMPTY_UNMARKED:
            return _status_entry(key, EntryStatus.EMPTY_UNMARKED)
        return _status_entry(
            key, EntryStatus.ERROR, reason=e.reason.value, detail=e.detail
        )
    except OSError as e:
        return _status_entry(key, EntryStatus.ERROR, reason="os_error", detail=str(e))

    assert query is not None
    records = [
        (chunk_key(key, i), encode_chunk(rows[start : start + CHUNK_ROWS]))
        for i, start in enumerate(range(0, len(rows), CHUNK_ROWS))
    ]
    header = {
        "status": EntryStatus.OK.value,
        "query": {"name": query.name, "sequence": query.sequence},
        "L": query.n_match_columns,
        "n_rows": len(rows),
        "truncated_at": truncated_at,
    }
    # Header after its chunks: keys in sorted order ('0' < 'h')
    records.append((header_key(key), _encode_header(header)))
    return records


def encode_store_entry_from_root(
    root: Path, filename: str, key: str
) -> StoreEntry | None:
    """The entry of ``<root>/<key>/<filename>``, or None if the file does not exist."""
    path = Path(root) / key / filename
    if not path.is_file():
        return None
    return encode_store_entry(key, path)


def _check_key(key: str) -> None:
    if not key or "|" in key or key == META_KEY:
        raise ValueError(f"invalid alignment store key: {key!r}")


# ---------------------------------------------------------------------------
# Writing and checking
# ---------------------------------------------------------------------------


def write_alignment_store(
    path: Path, entries: Iterable[StoreEntry], *, source_root: Path | str
) -> None:
    """Writes a new PDB alignment store.

    Entries are written as they come, then the ``__meta__`` row. Callers pass them
    sorted by ``key + "|"``, the order of their record keys. The file is built under
    a temporary name and published only once complete; an existing ``path`` raises
    ``FileExistsError``.
    """
    meta: dict[str, Any] = {
        "format": STORE_FORMAT,
        "format_version": STORE_FORMAT_VERSION,
        "reader_version": READER_VERSION,
        "build_date": datetime.now(UTC).date().isoformat(),
        "source_root": str(source_root),
    }

    def rows() -> Iterator[tuple[str, bytes]]:
        for entry in entries:
            yield from entry
        yield META_KEY, json.dumps(meta, sort_keys=True).encode("utf-8")

    write_sqlite_kv(path, rows(), page_size=STORE_PAGE_SIZE)


def _version_error(path: Path, problem: str) -> AlignmentStoreVersionError:
    return AlignmentStoreVersionError(
        f"template alignment store {path} {problem}; rebuild it with {CONVERTER}"
    )


def check_alignment_store(path: Path) -> None:
    """Checks that a file is a PDB alignment store this code can read.

    Meant for the main process at dataset construction; the connection it opens is
    closed again.

    Raises:
        FileNotFoundError: if the file does not exist.
        AlignmentStoreVersionError: if it has no meta row, another format, or was
            built with another format or reader version.
        AlignmentReadError: ``ZSTD_UNAVAILABLE`` without ``compression.zstd``.
    """
    path = Path(path)
    db = ReadOnlySQLite(path)
    try:
        raw = db.get(META_KEY)
    except sqlite3.DatabaseError as e:
        raise _version_error(path, f"cannot be read as SQLite ({e})") from e
    finally:
        db.close()
    if raw is None:
        raise _version_error(path, "has no __meta__ row")
    try:
        meta = json.loads(raw)
    except ValueError as e:
        raise _version_error(path, "has an unreadable __meta__ row") from e
    if not isinstance(meta, dict) or meta.get("format") != STORE_FORMAT:
        raise _version_error(path, "is not a template alignment store")
    versions = (meta.get("format_version"), meta.get("reader_version"))
    if versions != (STORE_FORMAT_VERSION, READER_VERSION):
        raise _version_error(
            path,
            f"was built with format/reader version {versions[0]}/{versions[1]}, "
            f"this code needs {STORE_FORMAT_VERSION}/{READER_VERSION}",
        )
    # The meta row is uncompressed, but every entry is zstd: without this check
    # each read would fail and every chain would get no templates
    if not zstd_available():
        raise AlignmentReadError(
            AlignmentErrorReason.ZSTD_UNAVAILABLE,
            f"{path}: reading the template alignment store requires "
            "Python >= 3.14 (compression.zstd)",
        )


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


class AlignmentStore:
    """A PDB alignment store opened for reading.

    The file is stat'ed once here (its size goes into every entry's source); the
    SQLite connection opens lazily, one per process (``ReadOnlySQLite``).

    Args:
        path (Path):
            Path to the store file.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.size = os.stat(self.path).st_size
        self._db = ReadOnlySQLite(self.path)

    def has_entry(self, key: str) -> bool:
        """Whether the store has an entry for ``key`` (one indexed lookup)."""
        return self._db.has(header_key(key))

    def source(self, key: str) -> AlignmentSource:
        """Source for an entry. No I/O: the store file was stat'ed here at open."""
        return AlignmentSource("sqlite", self.path, key, self.size)


class SqliteChunkReader(BaseReader):
    """Reader of one PDB alignment store entry."""

    def _open(self) -> None:
        source = self.source
        assert source.key is not None
        self._db = ReadOnlySQLite(source.path)
        self._key = source.key
        self._position = 0
        self._chunk_index = -1
        self._chunk: DecodedChunk | None = None

        raw = self._db.get(header_key(self._key))
        if raw is None:
            raise AlignmentReadError(
                AlignmentErrorReason.STORE_ENTRY,
                f"{source.path} has no entry for {self._key!r}",
            )
        header = _decode_header(raw)
        status = EntryStatus(header["status"])
        if status == EntryStatus.ERROR:
            raise AlignmentReadError(
                AlignmentErrorReason.STORE_ENTRY,
                f"{header.get('reason', '')}: {header.get('detail', '')}",
            )
        if (
            status == EntryStatus.EMPTY_UNMARKED
            and self._settings.empty_requires_marker
        ):
            raise AlignmentReadError(
                AlignmentErrorReason.EMPTY_UNMARKED,
                f"{self._key}: the alignment file was empty and had no "
                "EMPTY_TEMPLATE_OK marker",
            )
        if status != EntryStatus.OK:
            self.empty_file = True
            self.exhausted = True
            return

        query = header["query"]
        self.query = (
            None
            if query is None
            else QueryRow(query["name"], query["sequence"], header["L"])
        )
        self.n_match_columns = header["L"]
        self._n_rows = header["n_rows"]
        self._ends_truncated = header["truncated_at"] is not None
        self._check_query_required()

    def _load_chunk(self, index: int) -> DecodedChunk:
        if index != self._chunk_index:
            raw = self._db.get(chunk_key(self._key, index))
            if raw is None:
                raise AlignmentReadError(
                    AlignmentErrorReason.STORE_ENTRY,
                    f"{self._key}: chunk {index} is missing",
                )
            self._chunk = decode_chunk(raw)
            self._chunk_index = index
        assert self._chunk is not None
        return self._chunk

    def _produce(self, n: int) -> tuple[list[ProducedRow], StreamEnd]:
        rows: list[ProducedRow] = []
        while len(rows) < n and self._position < self._n_rows:
            chunk = self._load_chunk(self._position // CHUNK_ROWS)
            i = self._position % CHUNK_ROWS
            take = min(n - len(rows), len(chunk.names) - i)
            for j in range(i, i + take):
                defect = _DEFECTS[chunk.flags[j] & _DEFECT_MASK]
                rows.append(
                    (chunk.names[j], chunk.descriptions[j], chunk.aligned[j], defect)
                )
            self._position += take
        if len(rows) < n:
            return rows, ("truncated" if self._ends_truncated else "eof")
        return rows, None
