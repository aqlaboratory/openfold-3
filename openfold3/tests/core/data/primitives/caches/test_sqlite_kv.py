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

import multiprocessing
import os
import sqlite3
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import date
from pathlib import Path
from unittest.mock import patch
from urllib.parse import quote

import pytest

from openfold3.core.data.io.structure.ccd_sqlite import open_ccd, write_ccd_sqlite
from openfold3.core.data.primitives.caches import sqlite_kv
from openfold3.core.data.primitives.caches.sqlite_kv import (
    ReadOnlySQLite,
    write_sqlite_kv,
)

CCD_EXCERPT = Path(__file__).parents[4] / "test_data" / "ccd" / "components.excerpt.cif"

#: Seconds an interleaving test waits for a step of another thread; steps take
#: microseconds, so this is reached only when the test fails
_STEP_TIMEOUT = 10
#: Work of the stress test: reopens of the file, and the reads that overlap them
_N_REOPENS = 1000
_MIN_READS = 10_000
#: Seconds after which the stress test gives up; the work takes about one
_STRESS_TIMEOUT = 120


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


class _HookedLock:
    """Stands in for a connection's lock, and calls ``before_acquire(lock)`` in every
    thread that is about to take it."""

    def __init__(self, before_acquire) -> None:
        self._lock = threading.Lock()
        self._before_acquire = before_acquire

    def __enter__(self) -> None:
        self._before_acquire(self._lock)
        self._lock.acquire()

    def __exit__(self, *exc) -> None:
        self._lock.release()


def test_close_waits_for_a_read_in_flight(tmp_path):
    """A connection is not closed while another thread runs a statement on it."""
    path = tmp_path / "kv.sqlite"
    write_sqlite_kv(path, [("a", b"1")])
    events = []
    reading = threading.Event()
    finish_read = threading.Event()
    # The closing thread either waits for the lock, or closes the connection
    closer_moved = threading.Event()

    def note_wait_for_lock(lock):
        if lock.locked():
            closer_moved.set()

    class Connection(sqlite_kv._SharedConnection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.lock = _HookedLock(note_wait_for_lock)

        def execute(self, sql, *args):
            if not sql.startswith("SELECT"):
                return super().execute(sql, *args)
            events.append("read starts")
            reading.set()
            assert finish_read.wait(_STEP_TIMEOUT)
            cursor = super().execute(sql, *args)
            events.append("read ends")
            return cursor

        def close(self):
            events.append("close")
            closer_moved.set()
            super().close()

    with (
        patch.object(sqlite_kv, "_SharedConnection", Connection),
        ThreadPoolExecutor(2) as threads,
    ):
        try:
            read = threads.submit(ReadOnlySQLite(path).get, "a")
            assert reading.wait(_STEP_TIMEOUT)
            close = threads.submit(sqlite_kv.close_connection, path)
            assert closer_moved.wait(_STEP_TIMEOUT)
            events_during_read = list(events)
        finally:
            finish_read.set()
        assert read.result(_STEP_TIMEOUT) == b"1"
        close.result(_STEP_TIMEOUT)

    assert events_during_read == ["read starts"]
    assert events == ["read starts", "read ends", "close"]


def test_read_reconnects_when_its_connection_was_closed(tmp_path):
    """A read whose connection is closed by another thread, after it took the
    connection from the registry and before it used it, reads from a new one."""
    path = tmp_path / "kv.sqlite"
    write_sqlite_kv(path, [("a", b"1")])
    connections = []
    took_connection = threading.Event()
    closed = threading.Event()

    def hold_first_user(lock):
        if not took_connection.is_set():
            took_connection.set()
            assert closed.wait(_STEP_TIMEOUT)

    class Connection(sqlite_kv._SharedConnection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            connections.append(self)
            if len(connections) == 1:
                self.lock = _HookedLock(hold_first_user)

    with (
        patch.object(sqlite_kv, "_SharedConnection", Connection),
        ThreadPoolExecutor(1) as threads,
    ):
        try:
            read = threads.submit(ReadOnlySQLite(path).get, "a")
            assert took_connection.wait(_STEP_TIMEOUT)
            sqlite_kv.close_connection(path)
        finally:
            closed.set()
        assert read.result(_STEP_TIMEOUT) == b"1"

    first, second = connections
    assert first.is_closed
    assert not second.is_closed
    sqlite_kv.close_connection(path)


@pytest.mark.xfail(
    strict=True,
    reason="write_sqlite_kv closes this process's connection before it replaces the "
    "file, so a read in between reconnects to the old file and keeps it",
)
def test_read_during_overwrite_does_not_keep_the_old_file(tmp_path):
    path = tmp_path / "kv.sqlite"
    write_sqlite_kv(path, [("a", b"1")])
    db = ReadOnlySQLite(path)
    replace = os.replace

    def read_then_replace(src, dst):
        # A read of another thread, just before the new file is moved into place
        assert db.get("a") == b"1"
        replace(src, dst)

    with patch.object(sqlite_kv.os, "replace", read_then_replace):
        write_sqlite_kv(path, [("a", b"2")], overwrite=True)

    assert db.get("a") == b"2"


def _read_ccd_while_reopening_it(path: Path) -> list[str]:
    """One thread reads the CCD in a loop while the main thread opens (checks and
    closes) the same file ``_N_REOPENS`` times. Returns what went wrong."""
    stalled = ReadOnlySQLite(path)
    comp_ids = ["ALA", "GLY", "SER", "HOH", "MSE"]
    expected = {comp_id: stalled.get(f"c/{comp_id}") for comp_id in comp_ids}
    stop = threading.Event()
    problems = []
    n_reads = 0

    def stalled_job():
        nonlocal n_reads
        while not stop.is_set():
            comp_id = comp_ids[n_reads % len(comp_ids)]
            try:
                if stalled.get(f"c/{comp_id}") != expected[comp_id]:
                    problems.append(comp_id)
            except Exception as e:  # noqa: BLE001
                problems.append(repr(e))
            n_reads += 1

    thread = threading.Thread(target=stalled_job)
    thread.start()
    try:
        deadline = time.monotonic() + _STRESS_TIMEOUT
        n_reopens = 0
        # The first problem ends the run
        while not problems and (n_reopens < _N_REOPENS or n_reads < _MIN_READS):
            if time.monotonic() > deadline:
                problems.append(
                    f"only {n_reopens} reopens and {n_reads} reads after "
                    f"{_STRESS_TIMEOUT} s"
                )
                break
            open_ccd(path)
            n_reopens += 1
    finally:
        stop.set()
        thread.join()
    return problems


def test_stalled_job_thread_reads_ccd_while_next_job_opens_it(tmp_path):
    """A timed-out preparation job's thread keeps reading its CCD while the next
    job opens (checks and closes) the same file in the main thread.

    Run in a process of its own: unserialised use of a connection crashes the
    interpreter, which must fail this test and not end the test run.
    """
    path = tmp_path / "ccd.sqlite"
    write_ccd_sqlite(CCD_EXCERPT, path, source_date=date(2024, 1, 1))

    with ProcessPoolExecutor(
        1, mp_context=multiprocessing.get_context("spawn")
    ) as process:
        try:
            problems = process.submit(_read_ccd_while_reopening_it, path).result()
        except BrokenProcessPool:
            pytest.fail("the process reading and reopening the CCD crashed")

    assert problems == []
