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

"""Tests for the template metadata builder (structure arrays + metadata index)."""

import dataclasses
import shutil
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from openfold3.core.data.io.structure.ccd_sqlite import SQLiteCCD
from openfold3.core.data.io.structure.template_metadata import (
    SQLiteTemplateMetadataIndex,
    TemplateMetadataInfo,
    build_entry_metadata_from_cif,
    write_template_metadata_sqlite,
)
from openfold3.core.data.pipelines.preprocessing.template import (
    preprocess_template_structure_for_template,
)
from openfold3.core.data.resources.residues import MoleculeType
from scripts.data_preprocessing.build_template_metadata import main

MMCIF_DIR = Path(__file__).parents[2] / "test_data" / "mmcifs"
#: Entries of the CLI tests: a protein-DNA complex, a homo-hexamer, a monomer
ENTRIES = ("2q2k", "1kd8", "1ubq")
SNAPSHOT = "2026-10-15"


@pytest.fixture
def mirror(tmp_path) -> Path:
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    for pdb_id in ENTRIES:
        shutil.copy(MMCIF_DIR / f"{pdb_id}.cif", mirror / f"{pdb_id}.cif")
    return mirror


def _args(mirror, ccd_path, out, *, snapshot=SNAPSHOT, extra=()):
    return [
        "--mmcif-directory",
        str(mirror),
        "--snapshot-date",
        snapshot,
        "--ccd-file",
        str(ccd_path),
        "--structure-array-directory",
        str(out / "arrays"),
        "--output-path",
        str(out / f"template_metadata.v1.{snapshot}.sqlite"),
        *extra,
    ]


def _invoke(args):
    return CliRunner().invoke(main, [str(a) for a in args])


def _rows(path: Path) -> dict[str, bytes]:
    with sqlite3.connect(path) as conn:
        return dict(conn.execute("SELECT key, data FROM kv").fetchall())


def _npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as npz:
        return {k: npz[k] for k in npz.files}


def test_cli_builds_arrays_and_index(mirror, template_ccd_sqlite, tmp_path):
    out = tmp_path / "out"
    result = _invoke(
        _args(mirror, template_ccd_sqlite, out, extra=["--n-processes", "2"])
    )
    assert result.exit_code == 0, result.output
    index_path = out / f"template_metadata.v1.{SNAPSHOT}.sqlite"
    arrays = out / "arrays"
    assert sorted(p.name for p in out.iterdir()) == ["arrays", index_path.name]
    assert sorted(p.name for p in arrays.iterdir()) == sorted(ENTRIES)

    ccd = SQLiteCCD(template_ccd_sqlite)
    index = SQLiteTemplateMetadataIndex(index_path)
    assert index.info.snapshot_date == date.fromisoformat(SNAPSHOT)
    assert index.info.letter_table_sha1 == ccd.letter_table_sha1
    assert index.letters == ccd.letters

    # The index holds the records of the in-process record builder
    expected = []
    for pdb_id in ENTRIES:
        records, _ = build_entry_metadata_from_cif(
            mirror / f"{pdb_id}.cif", ccd, ccd.letters
        )
        expected += [dataclasses.replace(r, has_array=True) for r in records.values()]
    assert len(expected) == 1 + 6 + 2
    reference = tmp_path / "reference.sqlite"
    write_template_metadata_sqlite(
        expected, reference, info=TemplateMetadataInfo(), letters=ccd.letters
    )
    built_rows, reference_rows = _rows(index_path), _rows(reference)
    built_rows.pop("meta"), reference_rows.pop("meta")
    assert built_rows == reference_rows

    # The arrays are those of the template structure preprocessing
    for pdb_id in ENTRIES:
        reference_dir = tmp_path / "reference_arrays" / pdb_id
        preprocess_template_structure_for_template(
            mirror / f"{pdb_id}.cif",
            reference_dir,
            ccd,
            np.array([MoleculeType.PROTEIN]),
        )
        written = sorted(p.name for p in (arrays / pdb_id).iterdir())
        assert written == sorted(p.name for p in reference_dir.iterdir())
        for name in written:
            got, want = _npz(arrays / pdb_id / name), _npz(reference_dir / name)
            assert got.keys() == want.keys()
            for key in want:
                if want[key].dtype == object:
                    assert got[key].item() == want[key].item()
                else:
                    equal_nan = want[key].dtype.kind == "f"
                    assert np.array_equal(got[key], want[key], equal_nan=equal_nan), key
    ccd.close()


def test_cli_refuses_early_snapshot_date(mirror, template_ccd_sqlite, tmp_path):
    out = tmp_path / "out"
    result = _invoke(_args(mirror, template_ccd_sqlite, out, snapshot="1990-01-01"))
    assert result.exit_code == 1
    assert "after the snapshot date 1990-01-01" in str(result.exception)
    # Nothing is published
    assert list(out.iterdir()) == []


def test_cli_refuses_mirror_without_cif_files(template_ccd_sqlite, tmp_path):
    # A gzipped mirror has no <pdb_id>.cif names, so no entry would be read
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "1ubq.cif.gz").write_bytes(b"")
    out = tmp_path / "out"

    result = _invoke(_args(mirror, template_ccd_sqlite, out))

    assert result.exit_code == 1
    assert "No <pdb_id>.cif files" in str(result.exception)
    # Nothing is published
    assert not out.exists()


def test_cli_usage_errors(mirror, template_ccd_sqlite, tmp_path):
    out = tmp_path / "out"
    args = _args(mirror, template_ccd_sqlite, out)

    undated = list(args)
    undated[-1] = str(out / "template_metadata.sqlite")
    result = _invoke(undated)
    assert result.exit_code == 2
    assert "must contain the snapshot date" in result.output

    cif_ccd = tmp_path / "components.cif"
    cif_ccd.write_text("data_ALA\n")
    result = _invoke(_args(mirror, cif_ccd, out))
    assert result.exit_code != 0
    assert "build_ccd_sqlite.py" in str(result.exception)

    out.mkdir()
    (out / f"template_metadata.v1.{SNAPSHOT}.sqlite").write_bytes(b"")
    result = _invoke(args)
    assert isinstance(result.exception, FileExistsError)
    assert "already exists" in str(result.exception)
