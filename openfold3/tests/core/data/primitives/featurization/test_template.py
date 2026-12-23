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

"""Tests for template featurization: slot order, parent residue types, per-residue
masking and the regression fixtures of the base commit."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from biotite.structure import AtomArray

from openfold3.core.data.pipelines.featurization.template import (
    featurize_template_structures_of3,
)
from openfold3.core.data.primitives.featurization import template as fz
from openfold3.core.data.primitives.featurization.template import (
    gather_template_residue_features,
    parent_res_names,
)
from openfold3.core.data.primitives.structure.template import (
    TemplateSlice,
    TemplateSliceCollection,
)
from openfold3.core.data.resources.residues import RESTYPE_INDEX_3
from openfold3.tests.utils.template_helpers import STANDARD_LETTERS

GOLDEN_DIRECTORY = (
    Path(__file__).parents[4]
    / "test_data"
    / "template_featurization"
    / "golden_3f3b4b2d"
)
GAP = RESTYPE_INDEX_3["GAP"]

#: Standard residues plus modified ones, read from the CCD's one-letter codes
LETTERS = {
    **STANDARD_LETTERS,
    "MSE": "M",
    "SEP": "S",
    "TPO": "T",
    "SAR": "G",
    "AIB": "A",
    "PCA": "Q",
}

BACKBONE = ("N", "CA", "C")


def _chain(residues, *, first_res_id=1, coord_offset=0.0) -> AtomArray:
    """A template chain; ``residues`` are ``(res_name, atom names)`` or res_names
    (backbone plus CB, CA only for GLY)."""
    atoms: list[tuple[int, str, str]] = []
    for i, residue in enumerate(residues):
        if isinstance(residue, str):
            names = BACKBONE + (() if residue == "GLY" else ("CB",))
            residue = (residue, names)
        res_name, names = residue
        atoms.extend((first_res_id + i, res_name, name) for name in names)
    atom_array: AtomArray = AtomArray(len(atoms))
    atom_array.res_id[:] = [a[0] for a in atoms]
    atom_array.res_name[:] = [a[1] for a in atoms]
    atom_array.atom_name[:] = [a[2] for a in atoms]
    atom_array.coord = (
        np.arange(len(atoms) * 3, dtype=np.float64).reshape(-1, 3) + coord_offset
    )
    return atom_array


def _slice(atom_array, token_positions, repeats=None) -> TemplateSlice:
    n_res = len(np.unique(atom_array.res_id))
    repeats = [1] * n_res if repeats is None else repeats
    return TemplateSlice(
        atom_array=atom_array,
        query_token_positions=np.asarray(token_positions),  # type: ignore[arg-type]
        template_residue_repeats=np.asarray(repeats),  # type: ignore[arg-type]
    )


def _features(slots_by_chain, n_templates=4, n_tokens=12, **kwargs):
    kwargs.setdefault("letter_table", LETTERS)
    return featurize_template_structures_of3(
        TemplateSliceCollection(template_slices=slots_by_chain),
        n_templates,
        n_tokens,
        **kwargs,
    )


def _load_golden(path: Path):
    data = np.load(path)
    slots: dict[str, list] = {}
    for key in data["slot_keys"]:
        chain_id, slot = str(key).split("/")
        slots.setdefault(chain_id, [])
        if slot == "-":
            continue
        atoms: AtomArray = AtomArray(len(data[f"{key}/res_id"]))
        atoms.res_id = data[f"{key}/res_id"]
        atoms.res_name = data[f"{key}/res_name"]
        atoms.atom_name = data[f"{key}/atom_name"]
        atoms.coord = data[f"{key}/coord"]
        slots[chain_id].append(
            TemplateSlice(
                atoms,
                data[f"{key}/query_token_positions"],
                data[f"{key}/template_residue_repeats"],
            )
        )
    expected = {
        str(k).removeprefix("feature/"): data[k]
        for k in data.files
        if str(k).startswith("feature/")
    }
    return slots, int(data["n_templates"]), int(data["n_tokens"]), expected


@pytest.mark.parametrize(
    "path", sorted(GOLDEN_DIRECTORY.glob("*.npz")), ids=lambda p: p.stem
)
def test_matches_base_commit_features(path):
    """Standard, fully resolved templates featurize exactly as at the base commit."""
    slots, n_templates, n_tokens, expected = _load_golden(path)

    features = _features(slots, n_templates=n_templates, n_tokens=n_tokens)

    assert set(features) == set(expected)
    for name, value in features.items():
        assert value.numpy().dtype == expected[name].dtype, name
        np.testing.assert_array_equal(value.numpy(), expected[name], err_msg=name)


def test_empty_slot_keeps_later_slot_indices():
    first = _slice(_chain(["ALA", "SER"]), [0, 1])
    third = _slice(_chain(["TRP", "LYS"], coord_offset=100.0), [2, 3])

    features = _features({"A": [first, None, third]})
    alone = _features({"A": [None, None, third]})

    restype = features["template_restype"]
    assert (restype[1] == GAP).all()
    assert features["template_pseudo_beta_mask"][1].sum() == 0
    assert restype[2, 2] == RESTYPE_INDEX_3["TRP"]
    for name in features:
        np.testing.assert_array_equal(features[name][2], alone[name][2])


def test_failing_slot_writes_nothing():
    """A slot whose features fail leaves its row empty and no stale values."""
    slots = [
        _slice(_chain(["ALA"] * 6), list(range(6))),
        _slice(_chain(["SER"] * 10), list(range(10))),
        _slice(_chain(["GLY"] * 3), list(range(3))),
    ]
    real = fz.gather_template_residue_features
    calls = []

    def gather(atom_array, letter_table):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("bad slot")
        return real(atom_array, letter_table)

    with patch.object(fz, "gather_template_residue_features", gather):
        features = _features({"A": slots}, sample_id="1abc")

    assert (features["template_restype"][1] == GAP).all()
    assert features["template_frame_atom_coords"][1].abs().sum() == 0
    assert (features["template_restype"][0, :6] == RESTYPE_INDEX_3["ALA"]).all()
    assert (features["template_restype"][2, :3] == RESTYPE_INDEX_3["GLY"]).all()
    assert (features["template_restype"][2, 3:] == GAP).all()


def test_parent_residue_types():
    names = np.array(
        [
            "MSE",
            "SEP",
            "TPO",
            "SAR",
            "AIB",
            "PCA",
            "SEC",
            "PYL",
            "CRO",
            "DA",
            "UNK",
            "ZZZ",
        ]
    )
    assert parent_res_names(names, LETTERS).tolist() == [
        "MET",
        "SER",
        "THR",
        "GLY",
        "ALA",
        "GLN",
        "UNK",
        "UNK",
        "UNK",
        "UNK",
        "UNK",
        "UNK",
    ]


def test_modified_glycine_uses_ca_as_pseudo_beta():
    chain = _chain([("SAR", ("N", "CA", "C", "CN"))])
    res_names, pseudo_beta, _ = gather_template_residue_features(chain, LETTERS)
    np.testing.assert_array_equal(pseudo_beta[0], chain.coord[1])
    assert res_names.tolist() == ["GLY"]


def test_missing_atoms_mask_the_residue_only():
    chain = _chain(
        [
            ("ALA", ("N", "CA", "C")),  # no CB
            "SER",  # NaN N below
            ("LYS", ("N", "CA", "C", "CB")),  # unresolved below
            ("UNK", ("N", "CA", "C", "CB")),  # atoms used by name
        ]
    )
    chain.coord[4] = np.nan
    chain.coord[chain.res_id == 3] = np.nan

    features = _features({"A": [_slice(chain, [0, 1, 2, 3])]}, n_tokens=4)

    assert features["template_restype"][0].tolist() == [
        RESTYPE_INDEX_3[n] for n in ("ALA", "SER", "LYS", "UNK")
    ]
    assert features["template_pseudo_beta_mask"][0].tolist() == [0, 1, 0, 1]
    assert features["template_backbone_frame_mask"][0].tolist() == [1, 0, 0, 1]
    np.testing.assert_allclose(
        features["template_pseudo_beta_coords"][0, 3].numpy(), chain.coord[-1]
    )


def test_all_unresolved_slot_is_not_empty():
    chain = _chain(["ALA", "GLY"])
    chain.coord[:] = np.nan
    features = _features({"A": [_slice(chain, [3, 4])]}, n_tokens=6)

    restype = features["template_restype"][0]
    assert restype[3] == RESTYPE_INDEX_3["ALA"] and restype[4] == RESTYPE_INDEX_3["GLY"]
    assert (restype[[0, 1, 2, 5]] == GAP).all()
    assert features["template_pseudo_beta_mask"].sum() == 0
    assert features["template_pseudo_beta_coords"].abs().sum() == 0
