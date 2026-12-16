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

from unittest.mock import patch

import biotite.structure as struc
import numpy as np

from openfold3.core.data.resources import patches


def _chain(residues):
    """One chain of residues given as (res_name, atom names)."""
    atoms = []
    for res_id, (res_name, atom_names) in enumerate(residues, start=1):
        for atom_name in atom_names:
            atom = struc.Atom(
                np.zeros(3),
                chain_id="A",
                res_id=res_id,
                res_name=res_name,
                atom_name=atom_name,
                element=atom_name[0],
            )
            atoms.append(atom)
    return struc.array(atoms)


def test_chain_without_bonds_gives_an_empty_bond_list():
    # CA-only chain: no bond within or between residues
    chain = _chain([("ALA", ["CA"])] * 3)
    bonds = patches.connect_via_residue_names(chain)
    assert bonds.get_bond_count() == 0


def test_unknown_link_type_gives_no_inter_residue_bond():
    backbone = ["N", "CA", "C", "O"]
    original = patches.link_type
    with patch.object(
        patches, "link_type", lambda name: None if name == "XXX" else original(name)
    ):
        known = _chain([("ALA", backbone), ("ALA", backbone)])
        unknown = _chain([("ALA", backbone), ("XXX", backbone)])
        inter = patches._connect_inter_residue(
            known, struc.get_residue_starts(known, add_exclusive_stop=True)
        )
        assert inter.as_array()[:, :2].tolist() == [[2, 4]]  # C of ALA 1 to N of ALA 2
        inter = patches._connect_inter_residue(
            unknown, struc.get_residue_starts(unknown, add_exclusive_stop=True)
        )
        assert inter.get_bond_count() == 0
