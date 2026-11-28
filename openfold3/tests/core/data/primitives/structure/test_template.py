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

import pickle as pkl
from pathlib import Path

import numpy as np
import pytest

from openfold3.core.data.io.structure.ccd_sqlite import SQLiteCCD
from openfold3.core.data.io.structure.template_metadata import (
    DictTemplateMetadataIndex,
    TemplateMetadataInfo,
)
from openfold3.core.data.pipelines.sample_processing.template_candidates import (
    TemplateChainCache,
)
from openfold3.core.data.primitives.caches.format import (
    ClusteredDatasetStructureData,
    ProteinMonomerStructureData,
    ValidationDatasetStructureData,
)
from openfold3.core.data.primitives.structure.template import (
    align_template_to_query,
    map_token_pos_to_template_residues,
    parse_template_structure,
    subset_template_index_map,
)
from openfold3.tests.utils.template_helpers import (
    SyntheticChain,
    make_metadata,
    make_query_atom_array,
    make_template_candidate,
    write_template_structures,
)

# --- Back-compat of the deprecated template_ids cache field ---

PICKLED_CHAIN_DATA_FIXTURE = (
    Path(__file__).parents[4]
    / "test_data"
    / "dataset_caches"
    / "pickled_chain_data_3f3b4b2d.pkl"
)


def test_template_ids_pickled_caches_load():
    """Entries pickled with the 3f3b4b2d class definitions still unpickle."""
    pickled_entries = pkl.loads(PICKLED_CHAIN_DATA_FIXTURE.read_bytes())
    entries = {name: pkl.loads(value) for name, value in pickled_entries.items()}

    assert isinstance(entries["clustered"], ClusteredDatasetStructureData)
    assert isinstance(entries["validation"], ValidationDatasetStructureData)
    assert isinstance(entries["monomer"], ProteinMonomerStructureData)
    assert entries["clustered"].chains["A"].template_ids == ["2def_B", "3ghi_A"]
    assert entries["clustered"].chains["B"].template_ids is None
    assert entries["validation"].chains["A"].template_ids == []
    assert entries["monomer"].chains["1"].template_ids == ["4jkl_A"]


# --- Template candidates: residue maps, structure loading and slots ---

TEMPLATE_SEQUENCE = "MKTAYIAKQRGS"
TEMPLATE_RESIDUES = [
    "MET", "LYS", "THR", "ALA", "TYR", "ILE", "ALA", "LYS", "GLN", "ARG", "GLY", "SER"
]  # fmt: skip


@pytest.fixture
def template_world(tmp_path, template_ccd_sqlite):
    """Entry 1abc (protein chains A and B), as mmCIF and arrays."""
    ccd = SQLiteCCD(template_ccd_sqlite)
    chains = [
        SyntheticChain("A", "A", TEMPLATE_RESIDUES),
        SyntheticChain("B", "X", TEMPLATE_RESIDUES[:6], entity=2),
    ]
    records, cif_dir, array_dir = write_template_structures(
        tmp_path, ccd, {"1abc": chains}
    )
    metadata = DictTemplateMetadataIndex(
        records.values(), info=TemplateMetadataInfo(), letters=ccd.letters
    )
    yield ccd, records, cif_dir, array_dir, metadata
    ccd.close()


def _candidate(pairs, **kwargs):
    kwargs.setdefault("pdb_id", "1abc")
    return make_template_candidate(pairs, **kwargs)


def test_subset_template_index_map():
    candidate = _candidate([[1, 2], [2, 3], [5, 6]])
    query = make_query_atom_array({"A": "MKTAY"})

    assert subset_template_index_map(candidate, query) is candidate
    cropped = subset_template_index_map(candidate, query[query.res_id <= 2])
    assert cropped.idx_map.tolist() == [[1, 2], [2, 3]]
    assert not cropped.idx_map.flags.writeable
    assert subset_template_index_map(candidate, query[query.res_id == 4]) is None


@pytest.mark.parametrize("source", ["arrays", "cif"])
def test_parse_template_structure_sources(template_world, source):
    ccd, records, cif_dir, array_dir, _ = template_world
    sources = ((array_dir, "npz"),) if source == "arrays" else ((cif_dir, "cif"),)
    chain = parse_template_structure(
        _candidate([[1, 1]], label_chain_id="B", auth_chain_id="X"), sources, ccd
    )
    assert chain is not None
    assert np.unique(chain.res_id).tolist() == list(range(1, 7))


def test_parse_template_structure_probes_sources_in_order(template_world, tmp_path):
    ccd, _, cif_dir, array_dir, _ = template_world
    empty = tmp_path / "empty"
    empty.mkdir()
    candidate = _candidate([[1, 1]])

    assert parse_template_structure(candidate, ((empty, "npz"),), ccd) is None
    loaded = parse_template_structure(
        candidate, ((empty, "npz"), (cif_dir, "cif")), ccd
    )
    assert loaded is not None
    # A candidate with its own structure file needs no source
    direct = _candidate([[1, 1]], cif_path=cif_dir / "1abc.cif")
    assert parse_template_structure(direct, (), ccd) is not None


def test_parse_template_structure_memo_and_chain_cache(template_world):
    ccd, _, cif_dir, _, _ = template_world
    sources = ((cif_dir, "cif"),)
    cache = TemplateChainCache(2**30)
    memo = {}

    first = parse_template_structure(
        _candidate([[1, 1]]), sources, ccd, chain_memo=memo, chain_cache=cache
    )
    again = parse_template_structure(
        _candidate([[1, 1]]), sources, ccd, chain_memo=memo, chain_cache=cache
    )
    assert again is first
    # Every protein chain of the file was cached with the first parse
    path = cif_dir / "1abc.cif"
    assert set(cache.chain_ids(path)) == {"A", "B"}
    assert cache.get(path, "A") is first
    other = parse_template_structure(
        _candidate([[1, 1]], label_chain_id="B", auth_chain_id="X"),
        sources,
        ccd,
        chain_cache=cache,
    )
    assert other is not None and other is cache.get(path, "B")


def test_map_token_pos_to_template_residues(template_world):
    ccd, _, _, array_dir, _ = template_world
    template_chain = parse_template_structure(
        _candidate([[1, 1]]), ((array_dir, "npz"),), ccd
    )
    query = make_query_atom_array({"A": "MKTAYI"}, atomized=[("A", 2)])
    candidate = _candidate([[1, 3], [2, 4], [4, 6]])

    template_slice = map_token_pos_to_template_residues(
        candidate, query, template_chain
    )
    starts = np.flatnonzero(np.diff(template_slice.atom_array.res_id, prepend=-1) != 0)
    assert template_slice.atom_array.res_id[starts].tolist() == [3, 4, 6]
    assert template_slice.template_residue_repeats.tolist() == [1, 4, 1]
    assert template_slice.query_token_positions.tolist() == [0, 1, 2, 3, 4, 6]

    # A pair whose template residue does not exist cannot be paired
    missing = _candidate([[1, 3], [2, 40]])
    assert map_token_pos_to_template_residues(missing, query, template_chain) is None


def test_align_template_to_query_keeps_slots(template_world):
    ccd, _, _, array_dir, metadata = template_world
    query = make_query_atom_array({"A": "MKTAYIAKQRGS"})
    crop = query[query.res_id <= 6]
    sampled = [
        _candidate([[1, 1], [2, 2]]),  # filled
        _candidate([[10, 10], [11, 11]]),  # outside the crop
        _candidate([[1, 1]], pdb_id="9zzz"),  # no structure
        _candidate([[3, 3], [4, 40]]),  # cannot be paired
        _candidate([[5, 5], [6, 6]], row_index=5),  # filled
    ]

    slots = align_template_to_query(
        sampled,
        ((array_dir, "npz"),),
        ccd,
        atom_array_query_chain=crop,
        metadata=metadata,
        letters=ccd.letters,
    )

    assert [s is not None for s in slots] == [True, False, False, False, True]
    assert slots[4].query_token_positions.tolist() == [4, 5]

    # A structure that differs from its metadata record gives an empty slot
    drifted = DictTemplateMetadataIndex(
        [make_metadata("1abc", "A", "A", "W" * 12)],
        info=TemplateMetadataInfo(),
        letters=ccd.letters,
    )
    slots = align_template_to_query(
        sampled[:1],
        ((array_dir, "npz"),),
        ccd,
        atom_array_query_chain=crop,
        metadata=drifted,
        letters=ccd.letters,
    )
    assert slots == [None]


def test_parse_template_structure_without_entity_poly_seq(
    tmp_path, template_ccd_sqlite
):
    """A model CIF without entity_poly_seq gets no unresolved atoms added."""
    from biotite.structure.io import pdbx

    pdb_cif = Path(__file__).parents[4] / "test_data" / "mmcifs" / "2q2k.cif"
    model_cif = tmp_path / "model.cif"
    cif = pdbx.CIFFile.read(str(pdb_cif))
    for category in ("entity_poly_seq", "entity_poly", "pdbx_poly_seq_scheme"):
        del cif.block[category]
    cif.write(str(model_cif))

    ccd = SQLiteCCD(template_ccd_sqlite)
    pdb_chain, model_chain = (
        parse_template_structure(
            _candidate([[1, 1]], cif_path=path, label_chain_id="B"), (), ccd
        )
        for path in (pdb_cif, model_cif)
    )
    ccd.close()

    resolved = ~np.isnan(pdb_chain.coord).any(axis=1)
    assert not resolved.all()
    np.testing.assert_array_equal(model_chain.coord, pdb_chain.coord[resolved])
