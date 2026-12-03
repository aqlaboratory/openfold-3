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

"""Read-only access to single-table SQLite key/value files, and their writer.

Every file read through this module has one table,
``kv (key TEXT PRIMARY KEY, data BLOB NOT NULL)``, and is never modified once
published: a writer builds it under a temporary name and moves it into place.

Rules for readers:
- One connection per ``(pid, realpath)``, kept in a module registry and shared by
  every ``ReadOnlySQLite`` that points at the same file. Each connection has a lock,
  held across every statement and its fetch and across its close, so threads of a
  process can share it; a read that finds its connection closed by another thread
  reconnects.
- The connection opens lazily, on the first read in the process that reads, as
  ``file:<realpath>?mode=ro&immutable=1`` with ``mmap_size=0`` (plain reads, so no
  file pages are mapped into the process), a 4 MiB page cache and ``query_only``.
- Pickling carries only the path; the unpickled object connects on first use.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote

KV_TABLE_SQL = "CREATE TABLE kv (key TEXT PRIMARY KEY, data BLOB NOT NULL)"

# Page cache per connection, in KiB (negative values are KiB for SQLite)
_CACHE_SIZE_KIB = 4096


class _SharedConnection(sqlite3.Connection):
    """A connection whose statements and close are serialised by its lock.

    The sqlite3 module does not serialise the use of one connection by several
    threads: concurrent statements can return wrong rows, and a close during a read
    can crash the process.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lock = threading.Lock()
        self.is_closed = False


# Keyed by pid so a process never uses a connection opened by its parent
_CONNECTIONS: dict[tuple[int, str], _SharedConnection] = {}
_LOCK = threading.Lock()


def _connect_read_only(realpath: str) -> _SharedConnection:
    if not os.path.isfile(realpath):
        raise FileNotFoundError(f"SQLite file not found: {realpath}")
    conn = sqlite3.connect(
        f"file:{quote(realpath)}?mode=ro&immutable=1",
        uri=True,
        check_same_thread=False,
        factory=_SharedConnection,
    )
    try:
        conn.execute("PRAGMA mmap_size=0")
        conn.execute(f"PRAGMA cache_size=-{_CACHE_SIZE_KIB}")
        conn.execute("PRAGMA query_only=1")
    except BaseException:
        conn.close()
        raise
    return conn


def close_connection(path: Path | str) -> None:
    """Closes this process's connection to a file, if one is open.

    Any ``ReadOnlySQLite`` on the same file reconnects on its next read. A read
    running in another thread finishes first.
    """
    key = (os.getpid(), os.path.realpath(path))
    with _LOCK:
        conn = _CONNECTIONS.pop(key, None)
    if conn is not None:
        with conn.lock:
            conn.is_closed = True
            conn.close()


class ReadOnlySQLite:
    """Lazy, read-only view of a key/value SQLite file.

    Args:
        path (Path | str):
            Path to the SQLite file. It is resolved to its real path at construction.
    """

    def __init__(self, path: Path | str) -> None:
        self._realpath = os.path.realpath(path)

    def _connection(self) -> _SharedConnection:
        key = (os.getpid(), self._realpath)
        with _LOCK:
            conn = _CONNECTIONS.get(key)
            if conn is None:
                conn = _CONNECTIONS[key] = _connect_read_only(self._realpath)
        return conn

    def _fetchone(self, sql: str, key: str) -> tuple[Any, ...] | None:
        """Runs a single-row query under the connection's lock."""
        while True:
            conn = self._connection()
            with conn.lock:
                # Closed by another thread after it was taken from the registry
                if not conn.is_closed:
                    row: tuple[Any, ...] | None = conn.execute(sql, (key,)).fetchone()
                    return row

    def get(self, key: str) -> bytes | None:
        """Returns the value stored under ``key``, or None if there is none."""
        row = self._fetchone("SELECT data FROM kv WHERE key = ?", key)
        return None if row is None else bytes(row[0])

    def has(self, key: str) -> bool:
        """Whether a value is stored under ``key`` (without reading it)."""
        return self._fetchone("SELECT 1 FROM kv WHERE key = ?", key) is not None

    def close(self) -> None:
        """Closes this process's connection to the file (reopened lazily)."""
        close_connection(self._realpath)


def write_sqlite_kv(
    path: Path,
    items: Iterable[tuple[str, bytes]],
    *,
    page_size: int = 4096,
    overwrite: bool = False,
) -> None:
    """Writes key/value rows to a new SQLite file and moves it into place at ``path``.

    The file is built under a temporary name in the same directory and renamed to
    ``path`` only once it is complete, so ``path`` never holds a partial file. Rows
    are inserted in the order given; callers that want neighbouring keys on
    neighbouring pages pass them sorted.

    Args:
        path (Path):
            Destination of the file.
        items (Iterable[tuple[str, bytes]]):
            ``(key, data)`` pairs. May be a generator; a duplicate key raises
            ``sqlite3.IntegrityError``.
        page_size (int):
            SQLite page size of the new file.
        overwrite (bool):
            If False, an existing ``path`` raises ``FileExistsError``. If True,
            ``path`` is replaced, and this process's connection to the old file is
            then closed, so later reads see the new file.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {path}")

    tmp_path = path.parent / f".{path.name}.tmp-{os.getpid()}"
    try:
        tmp_path.unlink(missing_ok=True)  # left by a killed writer
        conn = sqlite3.connect(tmp_path)
        try:
            conn.execute(f"PRAGMA page_size={int(page_size)}")
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.execute(KV_TABLE_SQL)
            with conn:
                conn.executemany("INSERT INTO kv (key, data) VALUES (?, ?)", items)
        finally:
            conn.close()
        # Replace, then close: a connection closed before the replace could be
        # reopened on the old file by a read in between, and kept
        os.replace(tmp_path, path)
        close_connection(path)
    finally:
        tmp_path.unlink(missing_ok=True)
