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

"""Primitives for processing templates structures."""

import dataclasses
import logging
import pickle as pkl
from datetime import date, datetime
from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
from biotite.structure import AtomArray
from biotite.structure.io.pdbx import CIFFile

from openfold3.core.data.io.structure.atom_array import read_atomarray_from_npz
from openfold3.core.data.io.structure.ccd_sqlite import CCDLike
from openfold3.core.data.io.structure.cif import SkippedStructure, parse_mmcif
from openfold3.core.data.primitives.featurization.structure import get_token_starts
from openfold3.core.data.primitives.quality_control.logging_utils import (
    log_runtime_memory,
)
from openfold3.core.data.primitives.structure.cleanup import (
    remove_hydrogens,
    remove_non_CCD_atoms,
    remove_waters,
)
from openfold3.core.data.primitives.structure.metadata import get_cif_block
from openfold3.core.data.primitives.structure.unresolved import (
    add_unresolved_atoms,
)
from openfold3.core.data.resources.residues import (
    MOLECULE_TYPE_TO_RESIDUES_3,
    MoleculeType,
)

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class TemplateCandidate:
    """A template chain selected for a query chain, with its residue map.

    Produced by the template hit filter from one alignment row, or by CIF-direct from
    a user-supplied structure file. Several candidates can share a ``template_id``
    (one per domain row of the same chain); ``uid`` is unique within a candidate
    list. ``template_id`` is never parsed back into its parts.

    Attributes:
        template_id (str):
            ``f"{pdb_id}_{label_chain_id}"``, the stem of the chain's structure array.
            CIF-direct: ``f"{cif_stem}_{label_chain_id}"``.
        pdb_id (str):
            PDB ID of the template entry; CIF-direct: the CIF file stem.
        auth_chain_id (str):
            Author chain ID (``""`` for CIF-direct).
        label_chain_id (str):
            Label chain ID.
        row_index (int):
            1-based position of the hit row in its alignment; CIF-direct: 1-based
            position of the file in the query's template CIF paths.
        release_date (date | None):
            Release date of the template entry; None only for CIF-direct.
        idx_map (np.ndarray):
            Read-only ``(n, 2)`` int64 array, ``n >= 1``, of 1-based ``(query residue
            ID, template residue ID)`` pairs, strictly increasing in both columns.
        hit_name (str):
            Name of the hit row (CIF-direct: ``"<file name>:<label chain>"``); for
            logs only.
        cif_path (Path | None):
            The structure file of a CIF-direct candidate.
    """

    template_id: str
    pdb_id: str
    auth_chain_id: str
    label_chain_id: str
    row_index: int
    release_date: date | None
    idx_map: np.ndarray
    hit_name: str = ""
    cif_path: Path | None = None

    @property
    def uid(self) -> str:
        """Unique key of the candidate within its list."""
        return f"{self.template_id}#{self.row_index}"


@dataclasses.dataclass(frozen=True)
class TemplateCacheEntry:
    """Class storing the template alignment and query-to-template map.

    This is the in-memory form of a single entry in a per-chain template cache npz,
    used both when writing the cache during preprocessing and when reading it back
    during sample processing. Instances are immutable; use `dataclasses.replace` to
    derive a modified entry (see `subset_template_index_map`).

    Attributes:
        template_pdb_chain_id (str):
            The PDB+chain ID of the template structure.
        index (int):
            The row index of the template hit in the hmmsearch+hmmalign alignment.
        release_date (datetime | str):
            The release date of the template structure. The legacy training pipeline
            writes a "%Y-%m-%d" string, the inference pipeline a datetime.
        idx_map (np.ndarray[int]):
            Dictionary mapping tokens that fall into the crop to corresponding residue
            indices in the matching alignment.
        cif_path (Path | None):
            Original CIF file path for CIF-direct mode."""

    index: int
    release_date: datetime | str
    idx_map: np.ndarray[int]
    cif_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serializes to the plain dict stored under one template ID in the cache npz.

        None-valued fields are omitted so entries stay minimal, and `cif_path` is
        written as a string.
        """
        data = {
            "index": self.index,
            "release_date": self.release_date,
            "idx_map": self.idx_map,
        }
        if self.cif_path is not None:
            data["cif_path"] = str(self.cif_path)
        return data


@dataclasses.dataclass(frozen=False)
class TemplateSlice:
    """An AtomArray wrapper class for also storing the token positions.

    Attributes:
        atom_array (AtomArray):
            The AtomArray of the template. During training, this only contains the
            residues that align to query residues in the crop. During inference, this
            contains all residues of the template chain aligned to the query chain.
        query_token_positions (np.ndarray[int]):
            The token positions in the query structure.
        template_residue_repeats (np.ndarray[int]):
            Number of times to repeat each residue. Used for expanding template residue
            features for template residues that align to query residues tokenized per
            atom.
    """

    atom_array: AtomArray
    query_token_positions: np.ndarray[int]
    template_residue_repeats: np.ndarray[int]


@dataclasses.dataclass(frozen=False)
class TemplateSliceCollection:
    """Class for all cropped templates of all chains of a query assembly.

    Note: only contains templates for chains that have at least one residue that aligns
    to a query residue in the crop. Lists for chains that have no such templates are
    empty.

    Attributes:
        template_slices (dict[int, list[TemplateSlice]]):
            Dict mapping query chain ID to a list of cropped template AtomArray objects
            with the query token position to template residue ID map.
    """

    template_slices: dict[str, list[TemplateSlice]]


def get_query_structure_res_ids(atom_array_cropped_chain: AtomArray) -> np.ndarray[int]:
    """Retrieves residue IDs of the query structure for a given chain.

    Args:
        atom_array_cropped_chain (AtomArray):
            The cropped atom array for all chains.

    Returns:
        np.ndarray[int]:
            Residue IDs of the query structure for the given chain.
    """
    cropped_query_res_starts = struc.get_residue_starts(atom_array_cropped_chain)
    return atom_array_cropped_chain[cropped_query_res_starts].res_id.astype(int)


@log_runtime_memory(runtime_dict_key="runtime-template-proc-sample", multicall=True)
def sample_templates(
    assembly_data: dict[str, dict[str, Any]],
    template_cache_directory: Path | None,
    n_templates: int,
    take_top_k: bool,
    chain_id: str,
    template_structure_array_directory: Path | None,
    template_file_format: str,
    use_roda_monomer_format: bool = False,
) -> dict[str, TemplateCacheEntry] | dict[None]:
    """Samples templates to featurize for a given chain.

    Follows the logic in section 2.4 of the AF3 SI.

    Args:
        assembly_data (dict[str, dict[str, Any]]):
            Dict containing the alignment representatives and template IDs for each
            chain.
        template_cache_directory (Path | None):
            The directory where the template cache is stored during training. For
            inference, full paths to template cache entries are provided in the
            `template_alignment_file_path` field of the `Chain` class following template
            preprocessing.
        n_templates (int):
            The max number of templates to sample for each chain.
        take_top_k (bool):
            Whether to take the top K templates (True) or sample randomly (False).
        chain_id (str):
            The chain ID for which to sample the templates.
        template_structure_array_directory (Path | None):
            The directory where the preparsed and pre-processed template structure
            arrays are stored.
        template_file_format (str):
            The format of the template structures.
        use_roda_monomer_format (bool):
            Whether template cache filepath is expected to be in the s3 RODA monomer
            format: <aln_dir>/<mgy_id>/template.npz


    Returns:
        dict[str, TemplateCacheEntry] | dict[None]:
            The sampled template data per chain given chain.
    """
    if not template_structure_array_directory and not template_cache_directory:
        return {}

    chain_data = assembly_data[chain_id]
    template_ids = chain_data["template_ids"]
    if not template_ids:
        return {}

    template_ids = np.array(template_ids)

    # Subset the template IDs to only those that have a pre-parsed structure array
    # Some arrays may be missing due to preprocessing errors
    # TODO: add logging for this
    if template_structure_array_directory is not None:
        template_array_paths = []
        for template_id in template_ids:
            template_pdb_id = template_id.split("_")[0]
            template_struct_path = (
                template_structure_array_directory
                / f"{template_pdb_id}/{template_id}.{template_file_format}"
            )

            if not template_struct_path.exists():
                logger.warning(f"Template path does not exist: {template_struct_path}")

            template_array_paths.append(template_struct_path)

        template_ids = template_ids[
            np.array([p.exists() for p in template_array_paths]).astype(bool)
        ]

    l = len(template_ids)
    if l == 0:
        return {}

    # Sample actual number of templates to use
    if take_top_k:
        k = np.min([l, n_templates])
    else:
        k = np.min([np.random.randint(0, l + 1), n_templates])

    if k > 0 and template_cache_directory is not None:
        # Load template cache entry numpy file
        # From the representative ID during training
        if "alignment_representative_id" in chain_data:
            if use_roda_monomer_format:
                template_file_name = (
                    Path(chain_data["alignment_representative_id"]) / "template.npz"
                )
            else:
                template_file_name = Path(
                    chain_data["alignment_representative_id"] + ".npz"
                )

            template_cache_path = template_cache_directory / template_file_name

        # From the file path during inference
        else:
            template_cache_path = chain_data["cache_entry_file_path"]

        with np.load(template_cache_path, allow_pickle=True) as template_cache_npz:
            # Unpack into dict
            template_cache_entry = {
                key: value.item() for key, value in template_cache_npz.items()
            }

        # Randomly sample k templates (core PDB training sets) or take top k templates
        # (distillation, inference sets)
        if take_top_k:
            sampled_template_ids = template_ids[:k]
        else:
            sampled_template_ids = np.random.choice(template_ids, k, replace=False)

        # Wrap each subdict in a TemplateCacheEntry
        return {
            template_id: TemplateCacheEntry(
                index=template_cache_entry[template_id]["index"],
                release_date=template_cache_entry[template_id]["release_date"],
                idx_map=template_cache_entry[template_id]["idx_map"],
                # TODO: this will never read cif_path from the cache
            )
            for template_id in sampled_template_ids
        }

    else:
        return {}


def subset_template_index_map(
    template_cache_entry: TemplateCacheEntry, atom_array_query_chain: AtomArray
) -> TemplateCacheEntry | None:
    """Subsets the idx map to template residues that align to the query chain.

    Args:
        template_cache_entry (TemplateCacheEntry):
            An entry from the template cache, containing an n-by-2 numpy array, 1st col:
            query residue index, 2nd col: template residue index, only containing
            positions that are non-gapped in the aligned template sequence.
        atom_array_query_chain (AtomArray):
            The query atom array for the current query chain. During training, this only
            contains the residues that are in the crop. During inference, this contains
            all residues of the query chain.

    Returns:
        TemplateCacheEntry | None:
            A copy of the entry whose idx map is restricted to the query chain, or None
            if nothing aligns into it (for training samples, where the template falls
            outside the crop).
    """
    idx_map = template_cache_entry.idx_map
    idx_map = idx_map[idx_map[:, 0] != -1, :]

    # Subset idx map to template residues that are in the query chain
    res_in_query = np.unique(atom_array_query_chain.res_id.astype(int))
    idx_map_in_crop = idx_map[np.where(np.isin(idx_map[:, 0], res_in_query))[0]]

    # Zero (query, template) residue pairs in the crop
    if idx_map_in_crop.shape[0] == 0:
        return None

    return dataclasses.replace(template_cache_entry, idx_map=idx_map_in_crop)


@log_runtime_memory(
    runtime_dict_key="runtime-template-proc-align-parse", multicall=True
)
def parse_template_structure(
    template_structures_directory: Path | None,
    template_structure_array_directory: Path | None,
    template_pdb_chain_id: str,
    template_file_format: str,
    ccd: CIFFile | None,
    cif_assembly_cache: dict[str, tuple] | None = None,
    cif_path: Path | None = None,
) -> AtomArray:
    """Parses the template structure for the given chain.

    Args:
        template_structures_directory (Path | None):
            The directory where the raw template structures are stored.
        template_structure_array_directory (Path | None):
            The directory where the preparsed and pre-processed template structure
            arrays are stored.
        template_pdb_chain_id (str):
            The PDB+chain ID of the template structure.
        template_file_format (str):
            The format of the template structures.
        ccd (CIFFile | None):
            Parsed CCD file.
        cif_assembly_cache (dict[str, tuple] | None):
            Optional cache dictionary mapping PDB IDs to (cif_file, atom_array_assembly)
            tuples. Used to avoid re-parsing the same CIF file when multiple chains from
            the same structure are needed.
        cif_path (Path | None):
            Direct path to the CIF file for CIF-direct mode.

    Raises:
        ValueError:
            If neither template_structure_array_directory nor
            template_structures_directory nor cif_path is provided.

    Returns:
        AtomArray:
            The cleaned up template atom array for the given chain.
    """
    # Parse template IDs
    pdb_id, chain_id = template_pdb_chain_id.split("_")

    # Initialize cache if not provided
    if cif_assembly_cache is None:
        cif_assembly_cache = {}

    # Parse the pre-parsed template structure array
    if template_structure_array_directory is not None:
        template_structure_array_file = (
            template_structure_array_directory
            / f"{pdb_id}/{pdb_id}_{chain_id}.{template_file_format}"
        )

        if template_file_format == "pkl":
            with open(template_structure_array_file, "rb") as f:
                atom_array_template_chain = pkl.load(f)
        elif template_file_format == "npz":
            atom_array_template_chain = read_atomarray_from_npz(
                template_structure_array_file
            )
        else:
            raise ValueError(
                f"Invalid template structure array format: {template_file_format}. "
                "Only pickle or npz formats are supported."
            )

    # CIF-direct mode: use the provided CIF path directly
    elif cif_path is not None:
        cache_key = str(cif_path)
        if cache_key in cif_assembly_cache:
            cif_file, atom_array_template_assembly = cif_assembly_cache[cache_key]
            logger.info(f"[CACHE HIT] Using cached CIF-direct assembly for {cif_path}")
        else:
            result = parse_mmcif(cif_path)
            if isinstance(result, SkippedStructure):
                return None
            cif_file, atom_array_template_assembly = result
            cif_assembly_cache[cache_key] = (cif_file, atom_array_template_assembly)
            logger.info(f"[CIF-DIRECT] Parsed {cif_path}")

        atom_array_template_chain = clean_template_atom_array(
            atom_array_template_assembly, cif_file, chain_id, ccd
        )

    # Parse and clean the raw template structure file from directory
    elif template_structures_directory is not None:
        # Check cache first to avoid re-parsing the same CIF file for different chains
        if pdb_id in cif_assembly_cache:
            cif_file, atom_array_template_assembly = cif_assembly_cache[pdb_id]
            logger.info(f"[CACHE HIT] Using cached assembly for {pdb_id}")
        else:
            result = parse_mmcif(
                template_structures_directory / Path(f"{pdb_id}.{template_file_format}")
            )
            if isinstance(result, SkippedStructure):
                return None
            cif_file, atom_array_template_assembly = result
            cif_assembly_cache[pdb_id] = (cif_file, atom_array_template_assembly)
            logger.info(f"[CACHE MISS] Parsed and cached assembly for {pdb_id}")

        # Clean up the template atom array and subset to the chosen template chain
        atom_array_template_chain = clean_template_atom_array(
            atom_array_template_assembly, cif_file, chain_id, ccd
        )
    else:
        raise ValueError(
            "Either template_structure_array_directory or "
            "template_structures_directory or cif_path must be provided."
        )

    return atom_array_template_chain


@log_runtime_memory(
    runtime_dict_key="runtime-template-proc-align-clean", multicall=True
)
def clean_template_atom_array(
    atom_array_template_assembly: AtomArray,
    cif_file: CIFFile,
    template_chain_id: str | None,
    ccd: CCDLike,
) -> AtomArray:
    """Cleans up the template atom array for the given chain.

    Only called if the template cif files are not pre-parsed and pre-processed.

    Args:
        atom_array_template_assembly (AtomArray):
            The full template atom array of the assembly containing the template chain.
        cif_file (CIFFile):
            The parsed CIF file of the template structure.
        template_chain_id (str):
            The chain ID of the template chain.
        ccd (CCDLike):
            The CCD.

    Returns:
        AtomArray:
            The cleaned up template atom array for the given chain.
    """
    # Get matching chain from the template assembly using the PDB assigned chain ID
    if template_chain_id is not None:
        atom_array_template = atom_array_template_assembly[
            atom_array_template_assembly.label_asym_id == template_chain_id
        ]
    else:
        atom_array_template = atom_array_template_assembly

    # Clean up template atom array
    atom_array_template = remove_waters(atom_array_template)
    atom_array_template = remove_hydrogens(atom_array_template)
    atom_array_template = remove_non_CCD_atoms(atom_array_template, ccd)
    # A chain left without atoms is returned empty; callers leave such chains out
    if len(atom_array_template) == 0:
        return atom_array_template
    # A file without entity_poly_seq (a predicted model) is taken as fully modeled
    cif_block = get_cif_block(cif_file)
    if "entity_poly_seq" in cif_block:
        # TODO: add flag to turn off atom check assert/error when introduced
        atom_array_template = add_unresolved_atoms(
            atom_array_template,
            cif_block,
            ccd,  # type: ignore[arg-type]  # only indexed as ccd[comp_id]
        )

    return atom_array_template


@log_runtime_memory(runtime_dict_key="runtime-template-proc-align-map", multicall=True)
def map_token_pos_to_template_residues(
    template_slices: list[TemplateSlice],
    template_cache_entry: TemplateCacheEntry,
    atom_array_query_chain: AtomArray,
    atom_array_template_chain: AtomArray,
) -> None:
    """Creates index maps for the template residues that align to the query chain.

    Note: during training, also subsets the template atom array to only contain residues
    that align to query residues in the crop.

    Args:
        template_slices (list[TemplateSlice]):
            List of atom arrays of a templates containing only residues that align to
            query residues and the corresponding token positions and the
            mapping from query token positions to template residue IDs.
        template_cache_entry (TemplateCacheEntry):
            An entry from the template cache, containing an n-by-2 numpy array, 1st col:
            query residue index, 2nd col: template residue index, only containing
            positions that are non-gapped in the aligned template sequence.
        atom_array_query_chain (AtomArray):
            The query atom array for the current query chain. During training, this only
            contains the residues that are in the crop. During inference, this contains
            all residues of the query chain.
        atom_array_template_chain (AtomArray):
            The template atom array for the current template chain.
    """
    idx_map_in_crop = template_cache_entry.idx_map

    # Get list of standard residues
    template_molecule_type_id = np.unique(atom_array_template_chain.molecule_type_id)
    if len(template_molecule_type_id) > 1:
        raise ValueError("Found chain with more than 1 molecule type.")
    else:
        standard_residues = MOLECULE_TYPE_TO_RESIDUES_3[
            MoleculeType(template_molecule_type_id)
        ]

    # Get template atom array with residues aligning to query residues in the crop
    atom_array_cropped_template = atom_array_template_chain[
        np.isin(
            atom_array_template_chain.res_id.astype(int),
            idx_map_in_crop[:, 1],
        )
    ]

    # Drop nonstandard residues without backbone or pseudo-beta atoms
    if ~np.all(np.isin(atom_array_cropped_template.res_name, standard_residues)):
        # Check if any non-standard residues are missing backbone or pseudo-beta atoms
        is_n = atom_array_cropped_template.atom_name == "N"
        is_ca = atom_array_cropped_template.atom_name == "CA"
        is_c = atom_array_cropped_template.atom_name == "C"

        is_gly = atom_array_cropped_template.res_name == "GLY"
        is_cb = atom_array_cropped_template.atom_name == "CB"
        is_pseudo_beta_atom = (is_gly & is_ca) | (~is_gly & is_cb)

        res_ids = atom_array_cropped_template.res_id.astype(np.int64)
        unique_res_ids, res_idx = np.unique(res_ids, return_inverse=True)

        # Accumulate presence for each required atom type
        has_atom = np.zeros((unique_res_ids.size, 4), dtype=bool)
        for col, mask in enumerate([is_n, is_ca, is_c, is_pseudo_beta_atom]):
            np.logical_or.at(has_atom[:, col], res_idx, mask)

        # Residues missing any of N/CA/C/pseudo-beta
        missing_res_mask = ~has_atom.all(axis=1)

        atom_array_cropped_template = atom_array_cropped_template[
            ~missing_res_mask[res_idx]
        ]
        idx_map_in_crop = idx_map_in_crop[
            np.isin(idx_map_in_crop[:, 1], unique_res_ids[~missing_res_mask])
        ]

    # Map query token positions to template residues
    query_token_atoms = atom_array_query_chain[get_token_starts(atom_array_query_chain)]

    # Get query tokens in the crop and to which template residues align
    query_token_atoms_aligned_cropped = query_token_atoms[
        np.isin(query_token_atoms.res_id, idx_map_in_crop[:, 0])
    ]
    # Expand residues tokenized per atom
    _, repeats = np.unique(query_token_atoms_aligned_cropped.res_id, return_counts=True)

    # Select highest occupancy residue for multi-occupancy residues
    residue_starts = struc.get_residue_starts(atom_array_cropped_template)
    if residue_starts.shape != repeats.shape:
        # sort 1st by residue id and 2nd by descending per-residue occupancy
        res_ids_multi_occ = atom_array_cropped_template[residue_starts].res_id
        occ_sums = np.add.reduceat(
            atom_array_cropped_template.occupancy, residue_starts
        )
        order = np.lexsort((-occ_sums, res_ids_multi_occ))
        res_ids_sorted = res_ids_multi_occ[order]

        # keep first occurrence per residue id
        order_to_keep = order[
            np.concatenate(([True], res_ids_sorted[1:] != res_ids_sorted[:-1]))
        ]
        mask_singleocc = np.isin(
            np.repeat(
                np.arange(residue_starts.shape[0]),
                np.diff(np.append(residue_starts, len(atom_array_cropped_template))),
            ),
            order_to_keep,
        )
        atom_array_cropped_template = atom_array_cropped_template[mask_singleocc]

        # Recompute residue starts
        residue_starts = struc.get_residue_starts(atom_array_cropped_template)

    # Skip if still misaligned
    if residue_starts.shape != repeats.shape:
        template_slice = None
    # Add token position annotation to template atom array mapping to the crop
    else:
        template_slice = TemplateSlice(
            atom_array=atom_array_cropped_template,
            query_token_positions=query_token_atoms_aligned_cropped.token_position,
            template_residue_repeats=repeats,
        )

    # Add to list of cropped + aligned template atom arrays for this chain
    if template_slice is not None:
        template_slices.append(template_slice)


@log_runtime_memory(runtime_dict_key="runtime-template-proc-align", multicall=True)
def align_template_to_query(
    sampled_template_data: dict[str, TemplateCacheEntry] | dict[None],
    template_structures_directory: Path | None,
    template_structure_array_directory: Path | None,
    template_file_format: str,
    ccd: CIFFile | None,
    atom_array_query_chain: AtomArray,
    cif_assembly_cache: dict[str, tuple] | None = None,
) -> list[AtomArray]:
    """Identifies the subset of atoms in the template that align to the query.

    Args:
        sampled_template_data (dict[str, TemplateCacheEntry] | dict[None]):
            The sampled template data per chain given chain.
        template_structures_directory (Path):
            The directory where the template structures are stored.
        template_structure_array_directory (Path):
            The directory where the preparsed and pre-processed template structure
            arrays are stored.
        template_file_format (str):
            The format of the template structures.
        ccd (CIFFile | None):
            Parsed CCD file.
        atom_array_query_chain (AtomArray):
            The cropped atom array containing atoms of the current protein chain.).
        cif_assembly_cache (dict[str, tuple] | None):
            Optional cache dictionary mapping PDB IDs to (cif_file, atom_array_assembly)
            tuples. Used to avoid re-parsing the same CIF file when multiple chains from
            the same structure are needed.

    Returns:
        list[AtomArray]:
            List of template AtomArrays subset to residues that align to any residue in
            the query atom array and with added ids indicating which token they map to
            in the query chain AtomArray.
    """
    if len(sampled_template_data) == 0:
        return []

    template_slices = []
    # Iterate over the k templates
    for template_pdb_chain_id, template_cache_entry in sampled_template_data.items():
        # Subset the idx map to template residues that align to the query crop for
        # training and skip if the template is outside the crop
        cropped_cache_entry = subset_template_index_map(
            template_cache_entry, atom_array_query_chain
        )
        if cropped_cache_entry is None:
            continue

        # Parse the template structure
        atom_array_template_chain = parse_template_structure(
            template_structures_directory,
            template_structure_array_directory,
            template_pdb_chain_id,
            template_file_format,
            ccd,
            cif_assembly_cache=cif_assembly_cache,
            cif_path=cropped_cache_entry.cif_path,
        )
        if atom_array_template_chain is None:
            continue

        # Create query token position to template residue ID map
        map_token_pos_to_template_residues(
            template_slices,
            cropped_cache_entry,
            atom_array_query_chain,
            atom_array_template_chain,
        )

    return template_slices
