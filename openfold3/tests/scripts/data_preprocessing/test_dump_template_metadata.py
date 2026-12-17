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

"""Tests for the template metadata index reader script."""

import json
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from openfold3.core.data.io.structure.template_metadata import (
    TemplateChainMetadata,
    TemplateMetadataInfo,
    write_template_metadata_sqlite,
)
from openfold3.core.data.resources.residues import MoleculeType
from scripts.data_preprocessing.dump_template_metadata import main


def _record(pdb_id, auth, label, sequence, resolved, **fields):
    return TemplateChainMetadata(
        pdb_id=pdb_id,
        auth_chain_id=auth,
        label_chain_id=label,
        release_date=fields.pop("release_date", date(2001, 2, 3)),
        sequence_bytes=sequence.encode("ascii"),
        resolved=np.asarray(resolved, dtype=bool),
        has_array=fields.pop("has_array", True),
        has_mmcif=fields.pop("has_mmcif", True),
        entity_id=fields.pop("entity_id", 1),
        molecule_type=int(MoleculeType.PROTEIN),
    )


RECORDS = [
    # Author chain A is label chain B: the case the l/ pointers exist for
    _record("1abc", "A", "B", "MKLV", [False, True, True, False]),
    _record("1abc", "C", "A", "GGS", [True, True, True], entity_id=2),
    _record("2xyz", "A", "A", "PEPT", [True] * 4, has_array=False),
]


@pytest.fixture
def run_local_index(tmp_path) -> Path:
    path = tmp_path / "template_metadata.sqlite"
    write_template_metadata_sqlite(
        RECORDS,
        path,
        info=TemplateMetadataInfo(snapshot_date=None, letter_table_sha1=None),
        letters={"ALA": "A", "GLY": "G"},
    )
    return path


def test_prints_meta_and_records(run_local_index):
    result = CliRunner().invoke(main, [str(run_local_index)])
    assert result.exit_code == 0, result.output
    assert "run-local (built at inference)" in result.output
    assert "letters: 2 components" in result.output
    assert "3 records (a/), 3 label pointers (l/)" in result.output
    assert "1abc  auth 'A'  label 'B'" in result.output
    # Unresolved residues in lowercase
    assert "  mKLv" in result.output
    assert "flags: has_mmcif" in result.output  # 2xyz has no array
    assert "INCONSISTENT" not in result.output


def test_selects_entries_and_reports_missing(run_local_index):
    result = CliRunner().invoke(main, [str(run_local_index), "2XYZ", "9zzz"])
    assert result.exit_code == 0, result.output
    assert "1 records (a/)" in result.output
    assert "2xyz  auth 'A'" in result.output
    assert "1abc" not in result.output
    assert "no records for: 9zzz" in result.output


def test_json_and_array_paths(run_local_index, tmp_path):
    arrays = tmp_path / "template_structure_arrays"
    (arrays / "1abc").mkdir(parents=True)
    (arrays / "1abc" / "1abc_B.npz").touch()
    result = CliRunner().invoke(
        main, [str(run_local_index), "1abc", "--json", "--array-directory", str(arrays)]
    )
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in result.output.splitlines()]
    assert [(r["auth_chain_id"], r["label_chain_id"]) for r in rows] == [
        ("A", "B"),
        ("C", "A"),
    ]
    # Arrays are named by label chain, records keyed by author chain
    assert rows[0]["array_path"].endswith("1abc/1abc_B.npz")
    assert rows[0]["array_exists"] is True
    assert rows[1]["array_exists"] is False
    assert rows[0]["n_resolved"] == 2
    assert rows[0]["release_date"] == "2001-02-03"


def test_summary_and_limit(run_local_index):
    result = CliRunner().invoke(main, [str(run_local_index), "--summary"])
    assert result.exit_code == 0, result.output
    assert "auth 'A'" not in result.output
    result = CliRunner().invoke(main, [str(run_local_index), "--limit", "1"])
    assert result.output.count("  auth ") == 1
    assert "2 more records" in result.output


def test_reports_dangling_pointer(run_local_index):
    with sqlite3.connect(run_local_index) as conn:
        conn.execute("DELETE FROM kv WHERE key = 'a/2xyz/A'")
        conn.execute("INSERT INTO kv VALUES ('l/1abc/Z', CAST('Q' AS BLOB))")
    conn.close()
    result = CliRunner().invoke(main, [str(run_local_index)])
    assert result.exit_code == 1
    assert "l/2xyz/A points to auth chain 'A', which has no record" in result.output
    assert "l/1abc/Z points to auth chain 'Q'" in result.output


def test_rejects_other_sqlite(tmp_path):
    path = tmp_path / "other.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE kv (key TEXT PRIMARY KEY, data BLOB NOT NULL)")
    conn.close()
    result = CliRunner().invoke(main, [str(path)])
    assert result.exit_code != 0
    assert "not a template metadata index" in result.output
