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

"""PDB alignment store: layout, meta row, entry statuses, reads and process
safety."""

import json
import os
import pickle
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest

from openfold3.core.data.io.sequence.template_alignment import (
    AlignmentErrorReason,
    AlignmentReadError,
    AlignmentReaderSettings,
    AlignmentSource,
    AlignmentStore,
    check_alignment_store,
    open_alignment_reader,
    sqlite_chunks,
)
from openfold3.core.data.io.sequence.template_alignment.base import (
    EMPTY_ALIGNMENT_MARKER,
    READER_VERSION,
)
from openfold3.core.data.io.sequence.template_alignment.sqlite_chunks import (
    META_KEY,
    STORE_FORMAT_VERSION,
    AlignmentStoreVersionError,
    SqliteChunkReader,
    encode_store_entry,
    write_alignment_store,
)
from openfold3.core.data.primitives.caches import sqlite_kv
from openfold3.tests.utils.template_helpers import (
    match_mask,
    read_all_rows,
    render_sto,
    synthetic_alignment,
    write_sto,
)
from openfold3.tests.utils.template_helpers import (
    write_alignment_store as build_store,
)

# compression.zstd is in the standard library from Python 3.14
pytest.importorskip("compression.zstd")

INFERENCE = AlignmentReaderSettings()
TRAINING = AlignmentReaderSettings(require_query=True, empty_requires_marker=True)


def _sto_file(path: Path, n_hits: int, seed: int) -> Path:
    rows = synthetic_alignment(n_hits, n_match=40, seed=seed)
    return write_sto(path, rows, rf=match_mask(rows[0].columns), block_width=25)


def _raw(path: Path):
    """The query row and hit rows of the raw file."""
    with open_alignment_reader(
        AlignmentSource.from_file(path), settings=INFERENCE
    ) as reader:
        return reader.query, read_all_rows(reader)


def _connection(path: Path):
    """This process's connection to a store, if open."""
    return sqlite_kv._CONNECTIONS.get((os.getpid(), os.path.realpath(path)))


@pytest.fixture
def store(tmp_path):
    files = {
        "1abc_A": _sto_file(tmp_path / "1abc_A" / "hmm_output.sto", 600, 1),
        "1abc_B": _sto_file(tmp_path / "1abc_B" / "hmm_output.sto", 3, 2),
        "2xyz_A": _sto_file(tmp_path / "2xyz_A" / "hmm_output.sto", 256, 3),
    }
    path = build_store(tmp_path / "store.sqlite", files)
    return path, files


def test_round_trip(store):
    path, files = store
    st = AlignmentStore(path)
    for key, raw in files.items():
        query, ref = _raw(raw)
        with open_alignment_reader(st.source(key), settings=TRAINING) as reader:
            assert isinstance(reader, SqliteChunkReader)
            assert reader.query == query
            # 100 rows at a time: reads cross the 256-row chunks
            assert read_all_rows(reader, 100) == ref


def test_missing_key(store):
    path, _ = store
    st = AlignmentStore(path)
    assert not st.has_entry("9zzz_Z")
    with pytest.raises(AlignmentReadError) as e:
        open_alignment_reader(st.source("9zzz_Z"), settings=TRAINING)
    assert e.value.reason == AlignmentErrorReason.STORE_ENTRY


def _store_with_meta(tmp_path, meta) -> Path:
    path = tmp_path / "bad.sqlite"
    rows = [] if meta is None else [(META_KEY, json.dumps(meta).encode())]
    sqlite_kv.write_sqlite_kv(path, rows)
    return path


@pytest.mark.parametrize(
    "meta, message",
    [
        (None, "has no __meta__ row"),
        (
            {
                "format": "of3-template-alignment-store",
                "format_version": STORE_FORMAT_VERSION,
                "reader_version": READER_VERSION + 1,
            },
            "format/reader version",
        ),
    ],
)
def test_meta_mismatch(tmp_path, meta, message):
    path = _store_with_meta(tmp_path, meta)
    with pytest.raises(AlignmentStoreVersionError, match=message) as e:
        check_alignment_store(path)
    assert isinstance(e.value, ValueError)
    assert "convert_template_alignments.py" in str(e.value)


def test_check_requires_zstd(store):
    path, _ = store
    with (
        patch.object(sqlite_chunks, "zstd_available", lambda: False),
        pytest.raises(AlignmentReadError, match="Python >= 3.14") as e,
    ):
        check_alignment_store(path)
    assert e.value.reason is AlignmentErrorReason.ZSTD_UNAVAILABLE


def test_lazy_connection_and_pickling(store):
    path, _ = store
    st = AlignmentStore(path)
    source = st.source("1abc_B")
    assert _connection(path) is None
    assert st.has_entry("1abc_B") and not st.has_entry("9zzz_Z")
    assert _connection(path) is not None
    again = pickle.loads(pickle.dumps(st))
    assert again.path == st.path and again.has_entry("1abc_B")
    assert pickle.loads(pickle.dumps(source)) == source


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_fork_safety(store):
    path, files = store
    st = AlignmentStore(path)
    _, ref = _raw(files["1abc_B"])
    with open_alignment_reader(st.source("1abc_B"), settings=TRAINING) as reader:
        assert read_all_rows(reader) == ref
    parent_conn = _connection(path)

    with warnings.catch_warnings():
        # Forking a process with threads warns; the child only reads SQLite
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:  # pragma: no cover - child
        code = 1
        try:
            with open_alignment_reader(
                st.source("1abc_B"), settings=TRAINING
            ) as reader:
                ok = read_all_rows(reader) == ref
            own = _connection(path)
            code = 0 if ok and own is not parent_conn else 2
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    with open_alignment_reader(st.source("1abc_B"), settings=TRAINING) as reader:
        assert read_all_rows(reader) == ref


def test_entry_statuses(tmp_path):
    root = tmp_path / "root"
    marked = root / "1emp_A" / "hmm_output.sto"
    marked.parent.mkdir(parents=True)
    marked.write_bytes(b"")
    (marked.parent / EMPTY_ALIGNMENT_MARKER).touch()
    unmarked = root / "1emp_B" / "hmm_output.sto"
    unmarked.parent.mkdir()
    unmarked.write_bytes(b"")
    rows = synthetic_alignment(4, n_match=30, seed=4)
    no_rf = root / "1err_A" / "hmm_output.sto"
    no_rf.parent.mkdir()
    no_rf.write_text(render_sto(rows, rf=None))
    ok = _sto_file(root / "1ok_A" / "hmm_output.sto", 5, 6)

    entries = {
        key: encode_store_entry(key, path)
        for key, path in [
            ("1emp_A", marked),
            ("1emp_B", unmarked),
            ("1err_A", no_rf),
            ("1ok_A", ok),
        ]
    }
    path = tmp_path / "store.sqlite"
    write_alignment_store(path, (entries[k] for k in sorted(entries)), source_root=root)
    st = AlignmentStore(path)

    for settings in (TRAINING, INFERENCE):
        with open_alignment_reader(st.source("1emp_A"), settings=settings) as reader:
            assert reader.query is None and reader.exhausted
            assert len(reader.read(10)) == 0
    with pytest.raises(AlignmentReadError) as e:
        open_alignment_reader(st.source("1emp_B"), settings=TRAINING)
    assert e.value.reason == AlignmentErrorReason.EMPTY_UNMARKED
    with open_alignment_reader(st.source("1emp_B"), settings=INFERENCE) as reader:
        assert len(reader.read(10)) == 0
    with pytest.raises(AlignmentReadError) as e:
        open_alignment_reader(st.source("1err_A"), settings=TRAINING)
    assert e.value.reason == AlignmentErrorReason.STORE_ENTRY
    assert e.value.detail.startswith("rf_missing: ")
    with open_alignment_reader(st.source("1ok_A"), settings=TRAINING) as reader:
        assert read_all_rows(reader) == _raw(ok)[1]
