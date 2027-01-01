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

from pathlib import Path

import biotite.structure as struc
import numpy as np
import torch

from openfold3.core.data.io.structure.atom_array import read_atomarray_from_npz
from openfold3.core.data.primitives.permutation.mol_labels import (
    assign_mol_permutation_ids,
    chain_connected_molecule_iter,
)
from openfold3.core.utils.permutation_alignment import (
    get_sym_id_with_most_resolved_atoms,
)
from openfold3.tests.utils.custom_assert_utils import assert_atomarray_equal

TEST_DIR = Path(__file__).parent / "test_data" / "permutation_alignment"


def test_mol_symmetry_id_assignment():
    """Checks that permutation IDs are correctly assigned.

    This checks that the permutation IDs required to detect symmetry-equivalent parts of
    the AtomArray are working as expected.

    The test case here is a challenging structure with covalent ligands and symmetric
    molecules with different chain order that was manually verified.

    The input AtomArray was properly processed beforehand to have the additional IDs
    (like token IDs & component IDs) required for the permutation ID assignment.
    """
    atom_array_in = read_atomarray_from_npz(
        TEST_DIR / "inputs/npz/7pbd/7pbd_subset.npz"
    )
    atom_array_out = read_atomarray_from_npz(
        TEST_DIR / "outputs/npz/7pbd_subset_with-perm-ids.npz"
    )

    atom_array_out_test = assign_mol_permutation_ids(atom_array_in, retokenize=True)

    assert_atomarray_equal(atom_array_out, atom_array_out_test)

    # Assert retokenization
    assert np.array_equal(
        np.unique(np.diff(atom_array_out_test.token_id)), np.array([0, 1])
    )


def test_chain_connected_molecule_iter():
    """Checks that the chain-connected molecule iterator works as expected."""
    # Create AtomArray with three chains
    atom_array = struc.array(
        [
            struc.Atom([0, 0, 0], chain_id="A"),
            struc.Atom([0, 0, 0], chain_id="A"),
            struc.Atom([0, 0, 0], chain_id="A"),
            struc.Atom([0, 0, 0], chain_id="B"),
            struc.Atom([0, 0, 0], chain_id="B"),
            struc.Atom([0, 0, 0], chain_id="C"),
            struc.Atom([0, 0, 0], chain_id="C"),
        ]
    )

    # Add only a single connection between A and B
    atom_array.bonds = struc.BondList(7, np.array([(2, 3)]))

    atom_array_original = atom_array.copy()

    # Normal biotite molecule_iter returns 6 molecules
    assert len(struc.get_molecule_indices(atom_array)) == 6

    # Chain-connected molecule_iter should return chain-slices with A merged with B
    expected_slices = [atom_array[0:5], atom_array[5:7]]

    for mol_array, expected_array in zip(
        chain_connected_molecule_iter(atom_array), expected_slices, strict=False
    ):
        assert_atomarray_equal(mol_array, expected_array)

    # Verify that original atom_array was unchanged
    assert_atomarray_equal(atom_array, atom_array_original)


def test_get_sym_id_with_most_resolved_atoms():
    mol_sym_id = torch.tensor([1, 1, 1, 2, 2, 2])
    resolved_mask = torch.tensor([True, False, False, True, True, True])
    assert get_sym_id_with_most_resolved_atoms(resolved_mask, mol_sym_id) == (2, 3)

    # Float 0/1 masks should behave identically to boolean masks
    float_mask = resolved_mask.float()
    assert get_sym_id_with_most_resolved_atoms(float_mask, mol_sym_id) == (2, 3)

    # No resolved atoms: fall back to the first symmetry ID with count 0
    empty_mask = torch.zeros_like(resolved_mask)
    assert get_sym_id_with_most_resolved_atoms(empty_mask, mol_sym_id) == (1, 0)
