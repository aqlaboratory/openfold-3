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

"""Tests for the PDB alignment store converter CLI."""

import json
import signal
import sqlite3
import threading
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest
from click.testing import CliRunner

from openfold3.core.data.io.sequence.template_alignment import (
    AlignmentReaderSettings,
    AlignmentSource,
    AlignmentStore,
    check_alignment_store,
    open_alignment_reader,
)
from openfold3.core.data.io.sequence.template_alignment.base import (
    EMPTY_ALIGNMENT_MARKER,
)
from openfold3.tests.utils.template_helpers import (
    match_mask,
    read_all_rows,
    synthetic_alignment,
    write_sto,
)
from scripts.data_preprocessing import convert_template_alignments as script
from scripts.data_preprocessing.convert_template_alignments import main

# compression.zstd is in the standard library from Python 3.14
pytest.importorskip("compression.zstd")

TRAINING = AlignmentReaderSettings(require_query=True, empty_requires_marker=True)


@pytest.fixture
def alignment_root(tmp_path) -> Path:
    root = tmp_path / "pdb_full"
    for i, key in enumerate(["1abc_A", "1abc_B", "2xyz_A"]):
        rows = synthetic_alignment(50 * (i + 1), n_match=40, seed=i)
        write_sto(root / key / "hmm_output.sto", rows, rf=match_mask(rows[0].columns))
    (root / "3emp_A").mkdir()
    (root / "3emp_A" / "hmm_output.sto").write_bytes(b"")
    (root / "3emp_A" / EMPTY_ALIGNMENT_MARKER).touch()
    # A nucleic-acid representative: no alignment file
    (root / "4dna_A").mkdir()
    return root


def _invoke(root: Path, out: Path, *extra):
    return CliRunner().invoke(
        main, ["--alignment-root", str(root), "--out", str(out), *map(str, extra)]
    )


def test_convert(tmp_path, alignment_root):
    out = tmp_path / "staging" / "pdb_full.v1.2026-10-01.sqlite"
    out.parent.mkdir()
    result = _invoke(alignment_root, out, "--workers", 2)
    assert result.exit_code == 0, result.output
    assert f"Wrote 4 entries to {out}" in result.output

    check_alignment_store(out)
    with sqlite3.connect(out) as conn:
        assert conn.execute("PRAGMA page_size").fetchone()[0] == 65536
        (meta,) = conn.execute("SELECT data FROM kv WHERE key = '__meta__'").fetchone()
    assert json.loads(meta)["source_root"] == str(alignment_root)

    # Store reads are the reads of the raw files
    store = AlignmentStore(out)
    for key in ["1abc_A", "1abc_B", "2xyz_A"]:
        raw = AlignmentSource.from_file(alignment_root / key / "hmm_output.sto")
        with open_alignment_reader(raw, settings=TRAINING) as reader:
            ref = read_all_rows(reader)
            query = reader.query
        with open_alignment_reader(store.source(key), settings=TRAINING) as reader:
            assert reader.query == query
            assert read_all_rows(reader, 37) == ref
    with open_alignment_reader(store.source("3emp_A"), settings=TRAINING) as reader:
        assert reader.empty_file
    assert not store.has_entry("4dna_A")


def test_refuses_existing_output(tmp_path, alignment_root):
    out = tmp_path / "store.sqlite"
    out.write_bytes(b"")
    result = _invoke(alignment_root, out)
    assert isinstance(result.exception, FileExistsError)
    assert out.read_bytes() == b""


def _kill_this_process(alignment_root, filename, key):
    signal.raise_signal(signal.SIGKILL)


def test_dead_worker_fails_the_conversion(tmp_path, alignment_root, monkeypatch):
    monkeypatch.setattr(script, "encode_store_entry_from_root", _kill_this_process)
    out = tmp_path / "store.sqlite"
    results = []
    thread = threading.Thread(
        target=lambda: results.append(_invoke(alignment_root, out, "--workers", 2)),
        daemon=True,
    )
    thread.start()
    thread.join(timeout=120)
    assert not thread.is_alive(), "the conversion hangs after a worker died"
    assert isinstance(results[0].exception, BrokenProcessPool)
    assert [p.name for p in tmp_path.iterdir()] == ["pdb_full"]
