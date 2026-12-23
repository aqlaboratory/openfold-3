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

"""The Chemical Component Dictionary (CCD) as a read-only SQLite file.

Parsing the full ``components.cif`` takes minutes and gigabytes per process. The CCD
SQLite stores each component's CIF data block separately, so a process reads only the
components it needs.

Layout (a single ``kv`` table, see ``primitives/caches/sqlite_kv.py``, 4 KiB pages):
- ``c/{comp_id}``: the component's data block, as text compressed with zstd;
- ``letters``: UTF-8 JSON of the one-letter table (``resources/ccd_one_letter.py``);
- ``meta``: UTF-8 JSON with the format, schema version, source date and hash and the
  hash of the one-letter table.

Build one with ``scripts/data_preprocessing/build_ccd_sqlite.py``.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol, cast

from biotite.structure.io.pdbx import CIFBlock, CIFFile

from openfold3.core.config.config_utils import CCD_SQLITE_BUILD_HINT as _BUILD_HINT
from openfold3.core.data.primitives.caches.sqlite_kv import (
    ReadOnlySQLite,
    write_sqlite_kv,
)
from openfold3.core.data.primitives.structure.component import BiotiteCCDWrapper
from openfold3.core.data.resources.ccd_one_letter import (
    OneLetterTable,
    component_one_letter,
    letter_table_sha1,
)

CCD_SQLITE_FORMAT = "of3-ccd"
CCD_SQLITE_SCHEMA_VERSION = 1
CCD_SQLITE_SUFFIX = ".sqlite"

COMPONENT_KEY_PREFIX = "c/"
LETTERS_KEY = "letters"
META_KEY = "meta"

_PAGE_SIZE = 4096
_ZSTD_LEVEL = 3
# Parsed component blocks kept per process
_BLOCK_CACHE_SIZE = 512


class CCDLike(Protocol):
    """A CCD indexed as ``ccd[comp_id][category]``.

    Implemented by ``SQLiteCCD``, ``BiotiteCCDWrapper`` and a parsed ``CIFFile``.
    """

    def __getitem__(self, comp_id: str) -> Any: ...


def _zstd() -> ModuleType:
    # Imported lazily: compression.zstd is in the standard library from Python 3.14
    try:
        from compression import zstd  # novermin: guarded by the except below
    except ImportError as e:
        raise ImportError(
            "Reading or writing a CCD SQLite requires Python >= 3.14 "
            "(compression.zstd)."
        ) from e
    return zstd


def _component_key(comp_id: str) -> str:
    return f"{COMPONENT_KEY_PREFIX}{comp_id}"


class SQLiteCCD:
    """Read-only CCD backed by a CCD SQLite file.

    Drop-in for a parsed ``components.cif``: ``ccd[comp_id]`` returns the component's
    ``CIFBlock`` and ``ccd[comp_id][category]`` its category. Nothing is read until
    the first lookup (``open_ccd`` checks the meta row). Each process keeps its own
    connection (opened lazily) and a small LRU cache of parsed blocks; the cache is
    emptied by ``close()`` and when pickled.

    Args:
        path (Path):
            Path to the CCD SQLite file.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._db = ReadOnlySQLite(self._path)
        self._blocks: OrderedDict[str, CIFBlock] = OrderedDict()
        self._letters: dict[str, str] | None = None
        self._info: dict[str, Any] | None = None

    @property
    def path(self) -> Path:
        return self._path

    def __getitem__(self, comp_id: str) -> CIFBlock:
        block = self._blocks.get(comp_id)
        if block is not None:
            self._blocks.move_to_end(comp_id)
            return block

        data = self._db.get(_component_key(comp_id))
        if data is None:
            raise KeyError(f"Component ID '{comp_id}' not found in CCD.")

        block = CIFFile.deserialize(_zstd().decompress(data).decode()).block

        self._blocks[comp_id] = block
        if len(self._blocks) > _BLOCK_CACHE_SIZE:
            self._blocks.popitem(last=False)

        return block

    def _not_a_ccd_sqlite(self, found: str) -> ValueError:
        return ValueError(
            f"{self._path} is not a CCD SQLite of format {CCD_SQLITE_FORMAT!r}, "
            f"schema version {CCD_SQLITE_SCHEMA_VERSION} ({found}). {_BUILD_HINT}"
        )

    @property
    def info(self) -> dict[str, Any]:
        """The file's meta row.

        Raises:
            ValueError:
                If the file is not a CCD SQLite of the current schema version.
        """
        if self._info is None:
            data = self._db.get(META_KEY)
            if data is None:
                raise self._not_a_ccd_sqlite("no meta row")
            info = json.loads(data)
            if (
                info.get("format") != CCD_SQLITE_FORMAT
                or info.get("schema_version") != CCD_SQLITE_SCHEMA_VERSION
            ):
                raise self._not_a_ccd_sqlite(
                    f"format {info.get('format')!r}, "
                    f"schema version {info.get('schema_version')!r}"
                )
            self._info = info
        return self._info

    @property
    def letters(self) -> OneLetterTable:
        """The stored one-letter table (comp_id -> letter, "X" entries omitted)."""
        if self._letters is None:
            self._letters = json.loads(cast(bytes, self._db.get(LETTERS_KEY)))
        return self._letters

    @property
    def letter_table_sha1(self) -> str:
        """Hash of the one-letter table, as recorded at build time."""
        return cast(str, self.info["letter_table_sha1"])

    def close(self) -> None:
        """Closes this process's connection and empties the caches.

        The next lookup reopens the connection.
        """
        self._db.close()
        self._blocks.clear()
        self._letters = None
        self._info = None

    def __getstate__(self) -> dict[str, Any]:
        return {"path": self._path}

    def __setstate__(self, state: dict[str, Any]) -> None:
        SQLiteCCD.__init__(self, state["path"])


def open_ccd(path: Path | str | None) -> CCDLike:
    """Opens the CCD configured by a ``ccd_file`` / ``ccd_file_path`` field.

    Args:
        path (Path | str | None):
            None for biotite's bundled CCD, or the path to a CCD SQLite file.

    Returns:
        CCDLike:
            ``BiotiteCCDWrapper`` for None, otherwise an ``SQLiteCCD``. The SQLite
            file's meta row is checked here and its connection closed again, so a
            wrong file fails where the CCD is configured; components are read on
            first lookup.

    Raises:
        ValueError:
            If the path is not a ``.sqlite`` file (e.g. a ``components.cif``), or
            not a CCD SQLite of the current schema version.
    """
    if path is None:
        return BiotiteCCDWrapper()

    path = Path(path)
    if path.suffix != CCD_SQLITE_SUFFIX:
        raise ValueError(f"{path}: CCD files are read from a CCD SQLite. {_BUILD_HINT}")

    ccd = SQLiteCCD(path)
    try:
        _ = ccd.info
    finally:
        ccd.close()
    return ccd


def _iter_cif_blocks(
    components_cif: Path, hasher: hashlib._Hash
) -> Iterator[tuple[str, bytes]]:
    """Yields ``(comp_id, block text)`` for each data block of a CIF file.

    The text of each block is kept byte for byte. Every byte of the file is fed to
    ``hasher``.
    """
    comp_id = None
    lines: list[bytes] = []
    with open(components_cif, "rb") as f:
        for line in f:
            hasher.update(line)
            if line.startswith(b"data_"):
                if comp_id is not None:
                    yield comp_id, b"".join(lines)
                comp_id = line[len(b"data_") :].strip().decode()
                lines = []
            if comp_id is not None:
                lines.append(line)
    if comp_id is None:
        raise ValueError(f"No CIF data blocks found in {components_cif}")
    yield comp_id, b"".join(lines)


def write_ccd_sqlite(
    components_cif: Path, output_path: Path, *, source_date: date
) -> dict[str, Any]:
    """Builds a CCD SQLite from a ``components.cif`` file.

    Args:
        components_cif (Path):
            The CCD in CIF format (one data block per component).
        output_path (Path):
            Output path. Must not exist.
        source_date (date):
            Release date of the CCD.

    Returns:
        dict:
            The meta row written to the file.
    """
    zstd = _zstd()
    hasher = hashlib.sha256()
    letters: dict[str, str] = {}
    meta: dict[str, Any] = {}

    def rows() -> Iterator[tuple[str, bytes]]:
        for comp_id, text in _iter_cif_blocks(components_cif, hasher):
            letter = component_one_letter(CIFFile.deserialize(text.decode()).block)
            if letter != "X":
                letters[comp_id] = letter

            yield _component_key(comp_id), zstd.compress(text, level=_ZSTD_LEVEL)

        table = dict(sorted(letters.items()))
        meta.update(
            format=CCD_SQLITE_FORMAT,
            schema_version=CCD_SQLITE_SCHEMA_VERSION,
            source_date=source_date.isoformat(),
            source_sha256=hasher.hexdigest(),
            letter_table_sha1=letter_table_sha1(table),
        )
        yield LETTERS_KEY, json.dumps(table, separators=(",", ":")).encode()
        yield META_KEY, json.dumps(meta, sort_keys=True).encode()

    write_sqlite_kv(output_path, rows(), page_size=_PAGE_SIZE)
    return meta
