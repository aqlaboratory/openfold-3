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

"""Tests for the read-only SQLite key/value helper and its writer."""

import os
import sqlite3
import threading
import time
from datetime import date
from pathlib import Path
from urllib.parse import quote

import pytest

from openfold3.core.data.io.structure.ccd_sqlite import open_ccd, write_ccd_sqlite
from openfold3.core.data.primitives.caches import sqlite_kv
from openfold3.core.data.primitives.caches.sqlite_kv import (
    ReadOnlySQLite,
    write_sqlite_kv,
)

CCD_EXCERPT = Path(__file__).parents[4] / "test_data" / "ccd" / "components.excerpt.cif"


def test_get_and_has(tmp_path):
    path = tmp_path / "kv.sqlite"
    write_sqlite_kv(path, [("a", b"1"), ("b", b"")])
    db = ReadOnlySQLite(path)
    assert db.get("a") == b"1"
    assert db.get("b") == b""
    assert db.get("c") is None
    assert db.has("a") and db.has("b") and not db.has("c")


def test_connection_settings(tmp_path, monkeypatch):
    path = tmp_path / "kv.sqlite"
    write_sqlite_kv(path, [("a", b"1")])
    uris = []
    connect = sqlite3.connect

    def spy(database, *args, **kwargs):
        uris.append(database)
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite_kv.sqlite3, "connect", spy)
    db = ReadOnlySQLite(path)
    db.get("a")
    db.get("a")
    assert uris == [f"file:{quote(os.path.realpath(path))}?mode=ro&immutable=1"]

    conn = db._connection()
    assert conn.execute("PRAGMA mmap_size").fetchone()[0] == 0
    assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
    assert conn.execute("PRAGMA cache_size").fetchone()[0] == -4096
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("INSERT INTO kv VALUES ('b', x'00')")


def test_writer_refuses_existing_path(tmp_path):
    path = tmp_path / "kv.sqlite"
    write_sqlite_kv(path, [("a", b"1")])
    with pytest.raises(FileExistsError):
        write_sqlite_kv(path, [("a", b"2")])
    assert ReadOnlySQLite(path).get("a") == b"1"


def test_writer_overwrite_is_seen_by_an_open_reader(tmp_path):
    path = tmp_path / "kv.sqlite"
    write_sqlite_kv(path, [("a", b"1")])
    db = ReadOnlySQLite(path)
    assert db.get("a") == b"1"
    write_sqlite_kv(path, [("a", b"2")], overwrite=True)
    assert db.get("a") == b"2"
    assert list(tmp_path.iterdir()) == [path]


def test_writer_failure_leaves_nothing(tmp_path):
    path = tmp_path / "kv.sqlite"

    def rows():
        yield "a", b"1"
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        write_sqlite_kv(path, rows())
    assert list(tmp_path.iterdir()) == []

    with pytest.raises(sqlite3.IntegrityError):
        write_sqlite_kv(path, [("a", b"1"), ("a", b"2")])
    assert list(tmp_path.iterdir()) == []


def test_stalled_job_thread_reads_ccd_while_next_job_opens_it(tmp_path):
    """A timed-out preparation job's thread keeps reading its CCD while the next
    job opens (checks and closes) the same file in the main thread."""
    path = tmp_path / "ccd.sqlite"
    write_ccd_sqlite(CCD_EXCERPT, path, source_date=date(2024, 1, 1))
    stalled = ReadOnlySQLite(path)
    comp_ids = ["ALA", "GLY", "SER", "HOH", "MSE"]
    expected = {comp_id: stalled.get(f"c/{comp_id}") for comp_id in comp_ids}
    stop = threading.Event()
    problems = []

    def stalled_job():
        i = 0
        while not stop.is_set():
            comp_id = comp_ids[i % len(comp_ids)]
            try:
                if stalled.get(f"c/{comp_id}") != expected[comp_id]:
                    problems.append(comp_id)
            except Exception as e:  # noqa: BLE001
                problems.append(repr(e))
            i += 1

    thread = threading.Thread(target=stalled_job)
    thread.start()
    try:
        deadline = time.monotonic() + 1.0
        n_jobs = 0
        while time.monotonic() < deadline:
            open_ccd(path)
            n_jobs += 1
    finally:
        stop.set()
        thread.join()
    assert n_jobs > 0
    assert problems == []
