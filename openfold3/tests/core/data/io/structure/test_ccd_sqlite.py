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

"""Tests for the CCD SQLite."""

import hashlib
import json
import os
import pickle
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from biotite.structure.io.pdbx import CIFBlock, CIFCategory, CIFFile
from pydantic import ValidationError

from openfold3.core.data.framework.single_datasets.base_of3 import BaseOF3Dataset
from openfold3.core.data.framework.single_datasets.inference import InferenceDataset
from openfold3.core.data.io.structure.ccd_sqlite import SQLiteCCD, open_ccd
from openfold3.core.data.io.structure.cif import parse_mmcif
from openfold3.core.data.pipelines.preprocessing import template_inference
from openfold3.core.data.pipelines.preprocessing.template import (
    TemplatePreprocessorSettings,
)
from openfold3.core.data.pipelines.preprocessing.template_inference import (
    prepare_inference_template_inputs,
)
from openfold3.core.data.primitives.caches import sqlite_kv
from openfold3.core.data.primitives.caches.sqlite_kv import (
    ReadOnlySQLite,
    close_connection,
    write_sqlite_kv,
)
from openfold3.core.data.primitives.structure.component import BiotiteCCDWrapper
from openfold3.core.data.primitives.structure.template import (
    clean_template_atom_array,
)
from openfold3.core.data.resources.ccd_one_letter import (
    UNKNOWN_LETTER,
    component_one_letter,
    letter_table_sha1,
)
from openfold3.projects.of3_all_atom.config.dataset_config_components import (
    TemplateSettings,
)
from openfold3.projects.of3_all_atom.config.dataset_configs import (
    InferenceDatasetConfigKwargs,
    InferenceJobConfig,
    TrainingDatasetPaths,
)
from openfold3.projects.of3_all_atom.config.inference_query_format import (
    InferenceQuerySet,
)

TEST_DATA = Path(__file__).parents[4] / "test_data"
CCD_EXCERPT = TEST_DATA / "ccd" / "components.excerpt.cif"
CATEGORIES = ["chem_comp", "chem_comp_atom", "chem_comp_bond"]


@pytest.fixture(scope="module")
def excerpt_cif():
    return CIFFile.read(CCD_EXCERPT)


@pytest.fixture
def ccd(template_ccd_sqlite):
    return SQLiteCCD(template_ccd_sqlite)


def _connection_key(path) -> tuple[int, str]:
    """Key of this process's connection to a file in the sqlite_kv registry."""
    return (os.getpid(), os.path.realpath(path))


def _assert_columns_equal(actual, expected, *, numeric_as_float=False):
    if numeric_as_float:
        # Different CCD releases; compare the columns both have
        columns = [c for c in expected if c in actual]
        assert len(columns) >= len(list(expected)) // 2
    else:
        columns = list(expected)
    for column in columns:
        a = actual[column].as_array(str)
        e = expected[column].as_array(str)
        if numeric_as_float:
            try:
                np.testing.assert_allclose(a.astype(float), e.astype(float))
                continue
            except ValueError:
                pass
        np.testing.assert_array_equal(a, e, err_msg=column)


class TestEquivalence:
    def test_same_blocks_as_the_cif_file(self, ccd, excerpt_cif):
        assert len(excerpt_cif) == 34
        for comp_id, expected_block in excerpt_cif.items():
            block = ccd[comp_id]
            assert isinstance(block, CIFBlock)
            assert list(block) == list(expected_block)
            for category in CATEGORIES:
                if category not in expected_block:
                    with pytest.raises(KeyError):
                        block[category]
                    continue
                assert isinstance(block[category], CIFCategory)
                assert list(block[category]) == list(expected_block[category])
                _assert_columns_equal(block[category], expected_block[category])

    def test_same_values_as_biotite_ccd(self, ccd):
        biotite_ccd = BiotiteCCDWrapper()
        for category in CATEGORIES:
            # biotite's bundled CCD stores numbers as numbers; compare those as floats
            _assert_columns_equal(
                ccd["ALA"][category],
                biotite_ccd["ALA"][category],
                numeric_as_float=True,
            )


def test_missing_component_raises_key_error(ccd):
    with pytest.raises(KeyError, match="ZZZ"):
        ccd["ZZZ"]
    with pytest.raises(KeyError):
        BiotiteCCDWrapper()["ZZZZZ"]


class TestLazinessAndCache:
    def test_no_connection_before_first_access(self, template_ccd_sqlite):
        close_connection(template_ccd_sqlite)
        ccd = SQLiteCCD(template_ccd_sqlite)
        assert _connection_key(template_ccd_sqlite) not in sqlite_kv._CONNECTIONS
        ccd["ALA"]
        assert _connection_key(template_ccd_sqlite) in sqlite_kv._CONNECTIONS

    def test_repeated_access_reads_once(self, template_ccd_sqlite):
        keys = []
        original = ReadOnlySQLite.get

        def get(db, key):
            keys.append(key)
            return original(db, key)

        with patch.object(ReadOnlySQLite, "get", get):
            ccd = SQLiteCCD(template_ccd_sqlite)
            first = ccd["MSE"]
            for _ in range(5):
                assert ccd["MSE"] is first
                ccd["MSE"]["chem_comp_atom"]
        assert keys == ["c/MSE"]


class TestForkAndPickle:
    def test_pickle_carries_path_only(self, ccd, template_ccd_sqlite):
        ccd["ALA"]
        _ = ccd.letters, ccd.info
        assert ccd.__getstate__() == {"path": Path(template_ccd_sqlite)}
        restored = pickle.loads(pickle.dumps(ccd))
        assert len(restored._blocks) == 0
        assert restored._letters is None and restored._info is None
        assert restored["MSE"]["chem_comp"]["one_letter_code"].as_item() == "M"

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
    def test_forked_child_reopens(self, ccd, template_ccd_sqlite):
        ccd["ALA"]
        parent_conn = sqlite_kv._CONNECTIONS[_connection_key(template_ccd_sqlite)]

        read_fd, write_fd = os.pipe()
        with warnings.catch_warnings():
            # Forking a process with threads warns; the child only reads SQLite
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:  # child
            status = 1
            try:
                ok = (
                    ccd["GLY"]["chem_comp"]["id"].as_item() == "GLY"
                    and sqlite_kv._CONNECTIONS[_connection_key(template_ccd_sqlite)]
                    is not parent_conn
                )
                status = 0 if ok else 2
            finally:
                os.write(write_fd, bytes([status]))
                os._exit(0)

        os.close(write_fd)
        status = os.read(read_fd, 1)
        os.close(read_fd)
        os.waitpid(pid, 0)
        assert status == bytes([0])

        # The parent's connection still works and is still the registered one
        assert ccd["SER"]["chem_comp"]["id"].as_item() == "SER"
        assert (
            sqlite_kv._CONNECTIONS[_connection_key(template_ccd_sqlite)] is parent_conn
        )


class TestMetaAndLetters:
    def test_info(self, ccd):
        info = ccd.info
        assert info["format"] == "of3-ccd"
        assert info["schema_version"] == 1
        assert info["source_date"] == "2026-02-24"
        assert (
            info["source_sha256"]
            == hashlib.sha256(CCD_EXCERPT.read_bytes()).hexdigest()
        )
        assert set(info) == {
            "format",
            "schema_version",
            "source_date",
            "source_sha256",
            "letter_table_sha1",
        }

    def test_letters_and_hash(self, ccd, excerpt_cif):
        expected = dict(
            sorted(
                (comp_id, letter)
                for comp_id, block in excerpt_cif.items()
                if (letter := component_one_letter(block)) != UNKNOWN_LETTER
            )
        )
        assert dict(ccd.letters) == expected
        assert ccd.letter_table_sha1 == letter_table_sha1(expected)
        assert ccd.letters["PCA"] == "Q"
        assert "CRO" not in ccd.letters

    def test_not_a_ccd_sqlite(self, tmp_path):
        path = tmp_path / "other.sqlite"
        write_sqlite_kv(path, [("meta", json.dumps({"format": "other"}).encode())])
        with pytest.raises(ValueError, match="build_ccd_sqlite.py"):
            _ = SQLiteCCD(path).info


class TestOpenCCD:
    def test_unset_keeps_biotite_ccd(self):
        assert isinstance(open_ccd(None), BiotiteCCDWrapper)

    def test_sqlite_path(self, template_ccd_sqlite):
        ccd = open_ccd(template_ccd_sqlite)
        assert isinstance(ccd, SQLiteCCD)
        # The meta row was checked and the connection closed again
        assert _connection_key(template_ccd_sqlite) not in sqlite_kv._CONNECTIONS
        assert ccd.info["format"] == "of3-ccd"

    def test_non_ccd_sqlite_raises(self, tmp_path):
        path = tmp_path / "index.sqlite"
        meta = {"format": "of3-template-metadata", "schema_version": 1}
        write_sqlite_kv(path, [("meta", json.dumps(meta).encode())])
        with pytest.raises(ValueError, match="is not a CCD SQLite"):
            open_ccd(path)

    def test_cif_file_raises(self, tmp_path):
        with pytest.raises(ValueError, match="build_ccd_sqlite.py"):
            open_ccd(tmp_path / "components.cif")


# ---------------------------------------------------------------------------
# The ccd_file / ccd_file_path config fields and their consumers
# ---------------------------------------------------------------------------


def _query_set() -> InferenceQuerySet:
    return InferenceQuerySet.model_validate(
        {
            "queries": {
                "query": {
                    "chains": [
                        {
                            "molecule_type": "protein",
                            "chain_ids": "A",
                            "sequence": "ACDE",
                        }
                    ]
                }
            }
        }
    )


def _template_settings(tmp_path, **kwargs) -> TemplatePreprocessorSettings:
    return TemplatePreprocessorSettings(
        output_directory=tmp_path / "template_data", **kwargs
    )


def _training_ccd_file(tmp_path, value):
    for name in ["alignments", "structures", "reference_molecules"]:
        (tmp_path / name).mkdir(exist_ok=True)
    dataset_cache_file = tmp_path / "dataset_cache.json"
    dataset_cache_file.touch()
    with warnings.catch_warnings():
        # No template directory is set
        warnings.simplefilter("ignore", UserWarning)
        paths = TrainingDatasetPaths(
            dataset_cache_file=dataset_cache_file,
            alignments_directory=tmp_path / "alignments",
            target_structures_directory=tmp_path / "structures",
            target_structure_file_format="cif",
            reference_molecule_directory=tmp_path / "reference_molecules",
            ccd_file=value,
        )
    return paths.ccd_file


def _inference_kwargs_ccd_file_path(tmp_path, value):
    return InferenceDatasetConfigKwargs(ccd_file_path=value).ccd_file_path


def _inference_job_ccd_file_path(tmp_path, value):
    return InferenceJobConfig(
        query_set=_query_set(),
        template_preprocessor_settings=_template_settings(tmp_path),
        ccd_file_path=value,
    ).ccd_file_path


def _template_settings_ccd_file_path(tmp_path, value):
    return _template_settings(tmp_path, ccd_file_path=value).ccd_file_path


CCD_CONFIG_FIELDS = {
    "TrainingDatasetPaths.ccd_file": _training_ccd_file,
    "InferenceDatasetConfigKwargs.ccd_file_path": _inference_kwargs_ccd_file_path,
    "InferenceJobConfig.ccd_file_path": _inference_job_ccd_file_path,
    "TemplatePreprocessorSettings.ccd_file_path": _template_settings_ccd_file_path,
}


@pytest.mark.parametrize("field", list(CCD_CONFIG_FIELDS))
def test_ccd_config_field_rejects_a_cif_path(field, tmp_path):
    cif_path = tmp_path / "components.cif"
    cif_path.write_text("data_ALA\n")
    with pytest.raises(ValidationError, match="build_ccd_sqlite.py"):
        CCD_CONFIG_FIELDS[field](tmp_path, cif_path)


class _TrainingDataset(BaseOF3Dataset):
    """Holds only the CCD attributes of a training dataset."""

    _registered = True

    def __init__(self, ccd_file):
        self._ccd = None
        self._ccd_file = ccd_file


class TestCCDConsumers:
    def test_inference_dataset(self, tmp_path, template_ccd_sqlite):
        dataset = InferenceDataset(
            InferenceJobConfig(
                query_set=_query_set(),
                template_preprocessor_settings=_template_settings(tmp_path),
                ccd_file_path=template_ccd_sqlite,
            )
        )
        assert isinstance(dataset.ccd, SQLiteCCD)
        assert dataset.ccd.path == template_ccd_sqlite
        assert dataset.ccd["ALA"] is not None

    def test_template_inference_preparation(
        self, monkeypatch, tmp_path, template_ccd_sqlite
    ):
        opened = []

        def open_and_record(path):
            ccd = open_ccd(path)
            opened.append(ccd)
            return ccd

        monkeypatch.setattr(template_inference, "open_ccd", open_and_record)
        prepare_inference_template_inputs(
            _query_set(),
            TemplateSettings(),
            _template_settings(tmp_path, ccd_file_path=template_ccd_sqlite),
        )
        assert isinstance(opened[0], SQLiteCCD)
        assert opened[0].path == template_ccd_sqlite

    def test_training_dataset(self, template_ccd_sqlite):
        dataset = _TrainingDataset(template_ccd_sqlite)
        ccd = dataset.ccd
        assert isinstance(ccd, SQLiteCCD)
        assert ccd.path == template_ccd_sqlite
        assert dataset.ccd is ccd

        # The opened CCD keeps the dataset picklable and is reopened after unpickling
        assert ccd["ALA"] is not None
        restored = pickle.loads(pickle.dumps(dataset))
        assert restored.ccd.path == template_ccd_sqlite
        assert restored.ccd["ALA"] is not None


def test_template_cleaning_gives_the_same_output_as_the_cif_file(ccd, excerpt_cif):
    cif_file, atom_array = parse_mmcif(TEST_DATA / "mmcifs" / "1kd8.cif")

    expected = clean_template_atom_array(atom_array, cif_file, "A", excerpt_cif)
    actual = clean_template_atom_array(atom_array, cif_file, "A", ccd)

    # The chain has unresolved atoms, which are added from the CCD
    assert len(expected) > np.count_nonzero(atom_array.label_asym_id == "A")
    assert len(actual) == len(expected)
    np.testing.assert_array_equal(actual.coord, expected.coord)
    assert actual.get_annotation_categories() == expected.get_annotation_categories()
    for category in expected.get_annotation_categories():
        np.testing.assert_array_equal(
            actual.get_annotation(category),
            expected.get_annotation(category),
            err_msg=category,
        )
    assert actual.bonds == expected.bonds
