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

"""Tests for the template structure preprocessing script."""

import shutil
import warnings
from pathlib import Path

import numpy as np
import yaml
from click.testing import CliRunner

from scripts.data_preprocessing.preprocess_template_structures_of3 import main

TEST_MMCIF_DIR = Path(__file__).parents[2] / "test_data" / "mmcifs"


def _runner_yaml(tmp_path: Path, **settings) -> Path:
    path = tmp_path / "runner.yml"
    path.write_text(yaml.safe_dump({"template_preprocessor_settings": settings}))
    return path


def _structure_settings(tmp_path: Path) -> dict:
    """The runner yaml settings of the template structure preprocessing docs, with
    one template structure."""
    structure_directory = tmp_path / "structures"
    structure_directory.mkdir()
    shutil.copy(TEST_MMCIF_DIR / "1ubq.cif", structure_directory)
    return {
        "moltypes": "protein",
        "n_processes": 1,
        "chunksize": 1,
        "structure_directory": str(structure_directory),
        "structure_file_format": "cif",
        "structure_array_directory": str(tmp_path / "structure_arrays"),
    }


def _invoke(runner_yaml: Path):
    return CliRunner().invoke(main, ["--runner_yaml", str(runner_yaml)])


def test_writes_structure_arrays(tmp_path):
    settings = _structure_settings(tmp_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _invoke(_runner_yaml(tmp_path, **settings))

    assert result.exit_code == 0, result.output
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]
    entry_directory = Path(settings["structure_array_directory"]) / "1ubq"
    assert sorted(p.name for p in entry_directory.iterdir()) == [
        "1ubq_A.npz",
        "chain_id_to_moltype.npz",
    ]
    with np.load(entry_directory / "chain_id_to_moltype.npz", allow_pickle=True) as f:
        assert list(f["chain_id_to_mol_type"].item()) == ["A"]
