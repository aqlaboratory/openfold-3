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

"""This module contains building blocks for template feature generation."""

import dataclasses
import logging
from typing import Any

import biotite.structure as struc
import numpy as np
from biotite.structure import AtomArray

from openfold3.core.data.primitives.structure.template import TemplateSliceCollection
from openfold3.core.data.resources.ccd_one_letter import (
    UNKNOWN_LETTER,
    OneLetterTable,
    one_letter_to_parent_res_name3,
)

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=False)
class OF3TemplateFeaturePrecursor:
    """Dataclass for storing information for OF3 template feature generation.

    Attributes:
        res_names (np.ndarray[str]):
            The parent residue names of the template residues (from the CCD one-letter
            table; residues without a standard parent read "UNK"), "GAP" at tokens
            without an aligned template residue. Has shape [n_templates, n_tokens].
        pseudo_beta_atom_coords (np.ndarray[float]):
            The coordinates of the pseudo beta atoms (CA if the parent residue is GLY,
            else CB). NaN where the atom is absent or unresolved. Has shape
            [n_templates, n_tokens, 3].
        frame_atom_coords (np.ndarray[float]):
            The coordinates of the N, CA, and C atoms in this order along dim -2. NaN
            where an atom is absent or unresolved. Has shape
            [n_templates, n_tokens, 3, 3].
    """

    res_names: np.ndarray[str]
    pseudo_beta_atom_coords: np.ndarray[float]
    frame_atom_coords: np.ndarray[float]


def parent_res_names(res_names: np.ndarray, letter_table: OneLetterTable) -> np.ndarray:
    """Parent residue name per residue name; names that read 'X' map to 'UNK'."""
    unique_names, inverse = np.unique(np.asarray(res_names), return_inverse=True)
    parents = np.array(
        [
            one_letter_to_parent_res_name3(letter_table.get(str(name), UNKNOWN_LETTER))
            for name in unique_names
        ],
        dtype="U3",
    )
    return parents[inverse].reshape(np.shape(res_names))


def gather_template_residue_features(
    atom_array: AtomArray[Any], letter_table: OneLetterTable
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parent residue names, pseudo beta coordinates (n_res, 3) and N, CA, C
    coordinates (n_res, 3, 3) of a template slice, per residue.

    Atoms are looked up by name within each residue (the first match counts); a
    missing or non-finite atom is NaN, so its masks are 0 while the residue keeps its
    parent type.
    """
    starts: np.ndarray = struc.get_residue_starts(atom_array)
    n_res = len(starts)
    residue_of_atom = np.repeat(
        np.arange(n_res), np.diff(np.append(starts, len(atom_array)))
    )
    parents = parent_res_names(atom_array.res_name[starts], letter_table)
    is_gly = (parents == "GLY")[residue_of_atom]
    atom_names = atom_array.atom_name
    coord = np.asarray(atom_array.coord, dtype=np.float64)
    coord = np.where(np.isfinite(coord).all(axis=-1, keepdims=True), coord, np.nan)

    def first_atom(mask: np.ndarray) -> np.ndarray:
        # Index of the first atom of each residue that matches, -1 if none does
        index = np.full(n_res, -1, dtype=np.int64)
        hits = np.flatnonzero(mask)
        residues, first = np.unique(residue_of_atom[hits], return_index=True)
        index[residues] = hits[first]
        return index

    def gather(index: np.ndarray) -> np.ndarray:
        out = np.full((n_res, 3), np.nan)
        found = index >= 0
        out[found] = coord[index[found]]
        return out

    pseudo_beta = gather(
        first_atom(np.where(is_gly, atom_names == "CA", atom_names == "CB"))
    )
    frame = np.stack(
        [gather(first_atom(atom_names == name)) for name in ("N", "CA", "C")], axis=1
    )
    return parents, pseudo_beta, frame


def create_template_feature_precursor_of3(
    template_slice_collection: TemplateSliceCollection,
    n_templates: int,
    n_tokens: int,
    *,
    letter_table: OneLetterTable,
    sample_id: str | None = None,
) -> OF3TemplateFeaturePrecursor:
    """Generates set of precursor features for OF3 template feature generation.

    Template row i of every chain holds the chain's slot i. An empty slot (None), a
    chain without templates and every token without an aligned template residue stay
    "GAP" with NaN coordinates. A slot whose features cannot be computed is left
    empty too; nothing of it is written.

    Args:
        template_slice_collection (TemplateSliceCollection):
            The collection of cropped template atom arrays per chain, per template
            slot.
        n_templates (int):
            Number of templates.
        n_tokens (int):
            Number of tokens in the target structure.
        letter_table (OneLetterTable):
            The one-letter table giving each template residue its parent residue.
        sample_id (str | None):
            Name of the sample, for logs.

    Returns:
        OF3TemplateFeaturePrecursor:
            The precursor features for OF3 template feature generation. Includes
            residue names, pseudo beta atom coordinates, and N, CA, C atom coordinates.
    """
    res_names = np.full((n_templates, n_tokens), "GAP", dtype=np.dtype("U3"))
    pseudo_beta_atom_coords = np.full((n_templates, n_tokens, 3), np.nan, dtype=float)
    frame_atom_coords = np.full((n_templates, n_tokens, 3, 3), np.nan, dtype=float)

    for chain_id, template_slices in template_slice_collection.template_slices.items():
        # Template row = slot index, so an empty slot never shifts the later ones
        for slot_idx, template_slice in enumerate(template_slices):
            if template_slice is None:
                continue
            # Compute everything first, so that a failure writes nothing
            try:
                names, pseudo_beta, frame = gather_template_residue_features(
                    template_slice.atom_array, letter_table
                )
                token_positions = np.asarray(template_slice.query_token_positions)
                repeats = np.asarray(template_slice.template_residue_repeats)
                slot_res_names = np.repeat(names, repeats)
                slot_pseudo_beta = np.repeat(pseudo_beta, repeats, axis=0)
                slot_frame = np.repeat(frame, repeats, axis=0)
            except Exception:
                logger.warning(
                    "Template slot %d of chain %s of %s could not be featurized; it "
                    "is left empty",
                    slot_idx,
                    chain_id,
                    sample_id,
                    exc_info=True,
                )
                continue

            res_names[slot_idx, token_positions] = slot_res_names
            pseudo_beta_atom_coords[slot_idx, token_positions] = slot_pseudo_beta
            frame_atom_coords[slot_idx, token_positions] = slot_frame

    return OF3TemplateFeaturePrecursor(
        res_names=res_names,
        pseudo_beta_atom_coords=pseudo_beta_atom_coords,
        frame_atom_coords=frame_atom_coords,
    )
