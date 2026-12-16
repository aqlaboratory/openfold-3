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
"""Tests for DatasetCache LMDB construction and env lifecycle, and for the cache
fields the data pipeline no longer reads."""

import json
import pickle

import lmdb
import pytest

from openfold3.core.data.io.dataset_cache import read_datacache, write_datacache_to_json
from openfold3.core.data.primitives.caches.format import ClusteredDatasetCache
from openfold3.core.data.primitives.caches.lmdb import (
    LMDBDict,
    LMDBEnv,
    convert_datacache_to_lmdb,
)


class TestDatasetCacheFromLMDB:
    def test_from_lmdb_sets_lmdb_env(self, lmdb_cache):
        """from_lmdb should attach a live LMDBEnv to each LMDBDict."""
        env = lmdb_cache.structure_data._lmdb_env
        assert isinstance(env, LMDBEnv)
        assert isinstance(env.get(), lmdb.Environment)

    def test_from_json_produces_plain_dicts(self, json_cache):
        """from_json should produce plain dict fields, not LMDBDicts."""
        cache = read_datacache(json_cache)
        assert not isinstance(cache.structure_data, LMDBDict)
        assert not isinstance(cache.reference_molecule_data, LMDBDict)

    @pytest.mark.parametrize(
        "field",
        ["structure_data", "reference_molecule_data"],
        ids=["structure_data", "reference_molecule_data"],
    )
    def test_from_lmdb_fields_are_lmdb_dicts(self, lmdb_cache, field):
        """LMDB-backed caches should use LMDBDict, not plain dicts."""
        assert isinstance(getattr(lmdb_cache, field), LMDBDict)

    @pytest.mark.parametrize(
        ("field", "key", "attr", "expected"),
        [
            (
                "structure_data",
                "test0",
                "chains.0.alignment_representative_id",
                "test_id0",
            ),
            (
                "structure_data",
                "test1",
                "chains.0.alignment_representative_id",
                "test_id1",
            ),
            ("reference_molecule_data", "ALA", "canonical_smiles", "C[C@H](N)C(=O)O"),
        ],
        ids=[
            "structure_data-test0",
            "structure_data-test1",
            "reference_molecule_data-ALA",
        ],
    )
    def test_from_lmdb_lazy_read(self, lmdb_cache, field, key, attr, expected):
        """Individual key lookups should return correct data through the live env."""
        value = getattr(lmdb_cache, field)[key]
        for part in attr.split("."):
            value = value[part] if isinstance(value, dict) else getattr(value, part)
        assert value == expected

    def test_from_lmdb_env_shared_across_dicts(self, lmdb_cache):
        """Both LMDBDicts must share the same env (LMDB forbids multiple opens)."""
        assert (
            lmdb_cache.structure_data._lmdb_env
            is lmdb_cache.reference_molecule_data._lmdb_env
        )

    @pytest.mark.parametrize(
        "field",
        ["structure_data", "reference_molecule_data"],
        ids=["structure_data", "reference_molecule_data"],
    )
    def test_from_lmdb_missing_key_raises(self, lmdb_cache, field):
        """Accessing a non-existent key should raise KeyError."""
        with pytest.raises(KeyError):
            getattr(lmdb_cache, field)["nonexistent"]


def _legacy_cache_json() -> dict:
    """A cache as an older version of the format wrote it: with ``template_ids``."""
    return {
        "_type": "ClusteredDatasetCache",
        "name": "legacy-cache",
        "structure_data": {
            "1abc": {
                "release_date": "2020-01-01",
                "resolution": 2.0,
                "chains": {
                    "1": {
                        "label_asym_id": "A",
                        "auth_asym_id": "A",
                        "entity_id": 1,
                        "molecule_type": "PROTEIN",
                        "reference_mol_id": None,
                        "alignment_representative_id": None,
                        "template_ids": ["2def_B"],
                        "cluster_id": "prot-0",
                        "cluster_size": 1,
                    }
                },
                "interfaces": {"1_2": {"cluster_id": "int-0", "cluster_size": 1}},
            }
        },
        "reference_molecule_data": {},
    }


def test_template_ids_of_an_old_cache_are_not_written_to_json(tmp_path):
    """An old cache still loads with its template_ids; rewriting it drops them."""
    file = tmp_path / "legacy.json"
    file.write_text(json.dumps(_legacy_cache_json()))
    cache = ClusteredDatasetCache.from_json(file)
    assert cache.structure_data["1abc"].chains["1"].template_ids == ["2def_B"]
    out = tmp_path / "rewritten.json"

    write_datacache_to_json(cache, out)

    written_chain = json.loads(out.read_text())["structure_data"]["1abc"]["chains"]["1"]
    assert "template_ids" not in written_chain
    assert written_chain["cluster_id"] == "prot-0"
    reread = ClusteredDatasetCache.from_json(out)
    assert reread.structure_data["1abc"].chains["1"].template_ids is None


def test_template_ids_of_an_old_cache_are_not_written_to_lmdb(tmp_path):
    """Converting an old JSON cache to a pickled LMDB cache drops template_ids."""
    file = tmp_path / "legacy.json"
    # read_datacache expects the line layout of an indented JSON file
    file.write_text(json.dumps(_legacy_cache_json(), indent=4))
    lmdb_dir = tmp_path / "cache_lmdb"

    convert_datacache_to_lmdb(
        file, lmdb_dir, map_size=2 * (1024**2), structure_data_encoding="pkl"
    )

    with (
        lmdb.open(str(lmdb_dir), readonly=True, lock=False) as env,
        env.begin() as transaction,
    ):
        value = transaction.get(b"structure_data:1abc")
    chain = pickle.loads(value).chains["1"]
    assert "template_ids" not in vars(chain)
    assert chain.template_ids is None
    assert chain.cluster_id == "prot-0"
