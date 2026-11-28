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
import os
from collections.abc import MutableMapping, Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import biotite.structure as struc
import numpy as np
from biotite.structure import AtomArray
from biotite.structure.io.pdbx import CIFFile

from openfold3.core.data.io.structure.atom_array import read_atomarray_from_npz
from openfold3.core.data.io.structure.ccd_sqlite import CCDLike
from openfold3.core.data.io.structure.cif import SkippedStructure, parse_mmcif
from openfold3.core.data.io.structure.template_metadata import (
    ChainRuleError,
    chain_sequence_from_atom_array,
    select_single_residue_per_res_id,
)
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
from openfold3.core.data.resources.residues import STANDARD_PROTEIN_RESIDUES_3

if TYPE_CHECKING:
    from openfold3.core.data.io.structure.template_metadata import (
        TemplateMetadataIndex,
    )
    from openfold3.core.data.pipelines.sample_processing.template_candidates import (
        TemplateChainCache,
    )
    from openfold3.core.data.resources.ccd_one_letter import OneLetterTable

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


@dataclasses.dataclass(frozen=False)
class TemplateSlice:
    """An AtomArray wrapper class for also storing the token positions.

    Invariants (checked by ``map_token_pos_to_template_residues``, which builds it):
    - ``atom_array`` is one protein template chain with exactly one residue per
      residue ID, in strictly increasing residue ID order, and is a new array (the
      loaded template chain is never modified);
    - residue k of ``atom_array`` pairs with the k-th aligned query residue;
    - ``len(template_residue_repeats)`` is the number of residues, every repeat is at
      least 1 and the repeats sum to ``len(query_token_positions)``;
    - ``query_token_positions`` are unique, grouped per query residue in residue
      order (a query residue tokenized per atom has a repeat above 1).
    Unresolved atoms have NaN coordinates, and a residue may lack atoms entirely; the
    featurization masks them. All paired residues may be unresolved.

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

    Slot i of a chain is list index i: it holds the slice of the chain's i-th sampled
    template, or None if that template gives nothing for the chain (no aligned
    residue in the crop, structure not loadable, or inconsistent with its metadata).
    Empty slots are not compacted, so a slot's index always matches the draw. Chains
    without templates map to an empty list; chains that are not considered (not
    protein, too few tokens in the crop) have no key.

    Attributes:
        template_slices (dict[str, list[TemplateSlice | None]]):
            Dict mapping query chain ID to its template slots.
    """

    template_slices: dict[str, list[TemplateSlice | None]]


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


def subset_template_index_map(
    candidate: TemplateCandidate, atom_array_query_chain: AtomArray
) -> TemplateCandidate | None:
    """Subsets a candidate's residue map to the query residues of a chain.

    Args:
        candidate (TemplateCandidate):
            The template candidate, with its full ``(query residue ID, template
            residue ID)`` map.
        atom_array_query_chain (AtomArray):
            The query atom array for the current query chain. During training, this only
            contains the residues that are in the crop. During inference, this contains
            all residues of the query chain.

    Returns:
        TemplateCandidate | None:
            The candidate with its map restricted to the chain's residues, or None if
            no pair has its query residue in the chain (for training samples, where
            the template falls outside the crop).
    """
    idx_map = candidate.idx_map
    res_in_query = np.unique(atom_array_query_chain.res_id.astype(int))
    idx_map_in_crop = idx_map[np.isin(idx_map[:, 0], res_in_query)]

    # Zero (query, template) residue pairs in the crop
    if idx_map_in_crop.shape[0] == 0:
        return None
    if idx_map_in_crop.shape[0] == idx_map.shape[0]:
        return candidate

    idx_map_in_crop.setflags(write=False)
    return dataclasses.replace(candidate, idx_map=idx_map_in_crop)


def _find_template_structure_file(
    candidate: TemplateCandidate,
    template_structure_sources: Sequence[tuple[Path, str]],
) -> tuple[Path, bool] | None:
    """The structure file to load a candidate from, and whether it is an array.

    A directly given CIF file comes first; otherwise the first source directory with
    a file for the chain: ``<directory>/<pdb_id>/<pdb_id>_<label chain>.npz`` for
    structure arrays, ``<directory>/<pdb_id>.<format>`` for structure files.
    """
    if candidate.cif_path is not None:
        return Path(candidate.cif_path), False
    pdb_id = candidate.pdb_id
    for directory, file_format in template_structure_sources:
        is_array = file_format == "npz"
        if is_array:
            path = Path(directory) / pdb_id / f"{pdb_id}_{candidate.label_chain_id}.npz"
        else:
            path = Path(directory) / f"{pdb_id}.{file_format}"
        if path.is_file():
            return path, is_array
    return None


def _protein_label_chain_ids(
    cif_file: CIFFile, atom_array: AtomArray[Any]
) -> list[str]:
    """Label chain IDs of the protein chains of a parsed structure file.

    A chain is protein if the ``entity_poly.type`` of its entity is a polypeptide;
    in a file without ``entity_poly``, if it has a standard amino acid residue.
    """
    labels = atom_array.get_annotation("label_asym_id")
    unique_labels = list(dict.fromkeys(labels.tolist()))
    block = get_cif_block(cif_file)
    if "entity_poly" in block:
        entity_poly = block["entity_poly"]
        poly_types = dict(
            zip(
                entity_poly["entity_id"].as_array(str).tolist(),
                entity_poly["type"].as_array(str).tolist(),
                strict=True,
            )
        )
        protein_labels = []
        for label in unique_labels:
            entity_ids = np.unique(atom_array.entity_id[labels == label])
            if len(entity_ids) == 1 and poly_types.get(
                str(entity_ids[0]), ""
            ).startswith("polypeptide"):
                protein_labels.append(label)
        return protein_labels
    return [
        label
        for label in unique_labels
        if np.isin(
            atom_array.res_name[labels == label], STANDARD_PROTEIN_RESIDUES_3
        ).any()
    ]


def load_template_cif_chains(
    path: Path,
    label_chain_ids: Sequence[str] | None,
    ccd: CCDLike,
    cif_assembly_cache: MutableMapping[str, tuple[Any, ...]] | None,
) -> dict[str, AtomArray[Any]]:
    """The cleaned protein chains of a structure file.

    Args:
        path (Path):
            The structure file.
        label_chain_ids (Sequence[str] | None):
            The label chains to clean; None cleans every protein chain, leaving out
            (with a warning) chains that cannot be cleaned.
        ccd (CCDLike):
            The CCD.
        cif_assembly_cache (MutableMapping[str, tuple] | None):
            Parsed files of the sample, by real path.

    Returns:
        dict[str, AtomArray]:
            The cleaned chains by label chain ID; chains that are not protein or have
            no atoms are left out.
    """
    key = os.path.realpath(path)
    parsed = None if cif_assembly_cache is None else cif_assembly_cache.get(key)
    if parsed is None:
        parsed = parse_mmcif(path)
        if isinstance(parsed, SkippedStructure):
            return {}
        if cif_assembly_cache is not None:
            cif_assembly_cache[key] = parsed
    cif_file, atom_array_template_assembly = parsed

    protein_labels = _protein_label_chain_ids(cif_file, atom_array_template_assembly)
    if label_chain_ids is not None:
        protein_labels = [label for label in label_chain_ids if label in protein_labels]
    chains = {}
    for label in protein_labels:
        try:
            chain = clean_template_atom_array(
                atom_array_template_assembly, cif_file, label, ccd
            )
        except Exception as e:
            # A named chain's error is the caller's; one chain that cannot be
            # cleaned must not cost the file its other chains
            if label_chain_ids is not None:
                raise
            logger.warning(
                "Chain %s of template structure %s cannot be cleaned and is "
                "skipped: %s: %s",
                label,
                path,
                type(e).__name__,
                e,
            )
            continue
        if len(chain) > 0:
            chains[label] = chain
    return chains


@log_runtime_memory(
    runtime_dict_key="runtime-template-proc-align-parse", multicall=True
)
def parse_template_structure(
    candidate: TemplateCandidate,
    template_structure_sources: Sequence[tuple[Path, str]],
    ccd: CCDLike | None,
    *,
    cif_assembly_cache: MutableMapping[str, tuple] | None = None,
    chain_memo: MutableMapping[tuple[str, str], Any] | None = None,
    chain_cache: "TemplateChainCache | None" = None,
) -> AtomArray | None:
    """Loads the cleaned template chain of a candidate.

    The structure file is the candidate's own CIF file if it has one, else the first
    ``(directory, format)`` source that has a file for the chain: a structure array
    ``<directory>/<pdb_id>/<pdb_id>_<label chain>.npz`` for ``npz``, or the entry's
    structure file ``<directory>/<pdb_id>.<format>`` otherwise. The
    sample's memo and then the template chain cache are consulted before the file is
    read. The returned chain may be shared with other slots: callers must not modify
    it.

    Args:
        candidate (TemplateCandidate):
            The template candidate.
        template_structure_sources (Sequence[tuple[Path, str]]):
            Template structure directories and their formats, probed in order.
        ccd (CCDLike | None):
            The CCD; needed to clean chains parsed from structure files.
        cif_assembly_cache (MutableMapping[str, tuple] | None):
            Structure files parsed in this sample, by real path.
        chain_memo (MutableMapping[tuple, Any] | None):
            Chains loaded in this sample, by (real path, label chain ID).
        chain_cache (TemplateChainCache | None):
            The per-process template chain cache.

    Returns:
        AtomArray | None:
            The cleaned template chain, or None if no file exists for it or it is not
            a protein chain.
    """
    found = _find_template_structure_file(candidate, template_structure_sources)
    if found is None:
        return None
    path, is_array = found
    label = candidate.label_chain_id

    memo_key = (os.path.realpath(path), label)
    if chain_memo is not None and memo_key in chain_memo:
        return cast("AtomArray[Any] | None", chain_memo[memo_key])

    atom_array_template_chain = (
        chain_cache.get(path, label) if chain_cache is not None else None
    )
    if atom_array_template_chain is None:
        if is_array:
            atom_array_template_chain = read_atomarray_from_npz(path)
            if chain_cache is not None:
                chain_cache.put_file(path, {label: atom_array_template_chain})
        else:
            # With a chain cache, every protein chain of the file is cleaned and
            # cached, so later templates of the same entry are served from it
            chains = load_template_cif_chains(
                path,
                None if chain_cache is not None else [label],
                ccd,  # type: ignore[arg-type]  # callers with CIF sources pass a CCD
                cif_assembly_cache,
            )
            atom_array_template_chain = chains.get(label)
            if chain_cache is not None and chains:
                chain_cache.put_file(path, chains)

    if chain_memo is not None:
        chain_memo[memo_key] = atom_array_template_chain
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
    candidate_in_crop: TemplateCandidate,
    atom_array_query_chain: AtomArray,
    atom_array_template_chain: AtomArray,
) -> TemplateSlice | None:
    """Pairs the template residues of a candidate with the query tokens they align to.

    Residues are never dropped: residues that lack backbone or pseudo beta atoms are
    kept and masked in the featurization.

    Args:
        candidate_in_crop (TemplateCandidate):
            The candidate, with its residue map restricted to the query chain
            (``subset_template_index_map``).
        atom_array_query_chain (AtomArray):
            The query atom array for the current query chain. During training, this only
            contains the residues that are in the crop. During inference, this contains
            all residues of the query chain.
        atom_array_template_chain (AtomArray):
            The template atom array for the current template chain; not modified.

    Returns:
        TemplateSlice | None:
            The template slice, or None if the template residues or the query tokens
            do not match the residue map.
    """
    idx_map = candidate_in_crop.idx_map

    # Template residues that align to query residues in the crop (a new array)
    atom_array_cropped_template = atom_array_template_chain[
        np.isin(atom_array_template_chain.res_id.astype(int), idx_map[:, 1])
    ]
    # One residue name per residue ID
    atom_array_cropped_template = select_single_residue_per_res_id(
        atom_array_cropped_template
    )
    residue_starts = struc.get_residue_starts(atom_array_cropped_template)
    if not np.array_equal(
        atom_array_cropped_template.res_id[residue_starts].astype(int), idx_map[:, 1]
    ):
        return None

    # Query tokens of the aligned query residues, grouped per residue
    query_token_atoms = atom_array_query_chain[get_token_starts(atom_array_query_chain)]
    query_token_atoms = query_token_atoms[
        np.isin(query_token_atoms.res_id, idx_map[:, 0])
    ]
    if np.any(np.diff(query_token_atoms.res_id) < 0):
        return None
    # Expand residues tokenized per atom
    query_res_ids, repeats = np.unique(query_token_atoms.res_id, return_counts=True)
    if not np.array_equal(query_res_ids, idx_map[:, 0]):
        return None

    return TemplateSlice(
        atom_array=atom_array_cropped_template,
        query_token_positions=query_token_atoms.token_position,
        template_residue_repeats=repeats,
    )


def _matches_metadata(
    candidate: TemplateCandidate,
    atom_array_template_chain: AtomArray,
    metadata: "TemplateMetadataIndex",
    letters: "OneLetterTable",
) -> bool:
    """Whether a loaded template chain has the sequence of its metadata record."""
    record = metadata.get_by_label_chain(candidate.pdb_id, candidate.label_chain_id)
    if record is None:
        return False
    try:
        sequence = chain_sequence_from_atom_array(atom_array_template_chain, letters)
    except ChainRuleError:
        return False
    return sequence == record.sequence


@log_runtime_memory(runtime_dict_key="runtime-template-proc-align", multicall=True)
def align_template_to_query(
    sampled: Sequence[TemplateCandidate],
    template_structure_sources: Sequence[tuple[Path, str]],
    ccd: CCDLike | None,
    *,
    atom_array_query_chain: AtomArray,
    cif_assembly_cache: MutableMapping[str, tuple] | None = None,
    chain_memo: MutableMapping[tuple[str, str], Any] | None = None,
    chain_cache: "TemplateChainCache | None" = None,
    metadata: "TemplateMetadataIndex | None" = None,
    letters: "OneLetterTable | None" = None,
) -> list[TemplateSlice | None]:
    """Builds the template slots of a query chain, one per sampled candidate.

    Slot i holds the slice of ``sampled[i]``, or None (an empty slot) if:
    - no pair of its residue map has its query residue in the chain;
    - its structure cannot be loaded;
    - the loaded chain's sequence differs from its metadata record (skipped for
      directly given CIF files and without ``metadata``);
    - its residues or tokens do not match the residue map.
    Empty slots are kept, so slot indices always match the draw.

    Args:
        sampled (Sequence[TemplateCandidate]):
            The sampled template candidates of the chain, in slot order.
        template_structure_sources (Sequence[tuple[Path, str]]):
            Template structure directories and their formats, probed in order.
        ccd (CCDLike | None):
            The CCD; needed to clean chains parsed from structure files.
        atom_array_query_chain (AtomArray):
            The cropped atom array containing atoms of the current protein chain.
        cif_assembly_cache (MutableMapping[str, tuple] | None):
            Structure files parsed in this sample, by real path.
        chain_memo (MutableMapping[tuple, Any] | None):
            Chains loaded in this sample.
        chain_cache (TemplateChainCache | None):
            The per-process template chain cache.
        metadata (TemplateMetadataIndex | None):
            The template metadata the candidates were selected with.
        letters (OneLetterTable | None):
            The one-letter table of the metadata.

    Returns:
        list[TemplateSlice | None]:
            One slot per sampled candidate.
    """
    slots: list[TemplateSlice | None] = []
    for candidate in sampled:
        # Restrict the residue map to the query chain (the crop, in training)
        candidate_in_crop = subset_template_index_map(candidate, atom_array_query_chain)
        if candidate_in_crop is None:
            slots.append(None)
            continue

        try:
            atom_array_template_chain = parse_template_structure(
                candidate_in_crop,
                template_structure_sources,
                ccd,
                cif_assembly_cache=cif_assembly_cache,
                chain_memo=chain_memo,
                chain_cache=chain_cache,
            )
        except Exception:
            logger.debug(
                f"Template structure {candidate.template_id} could not be loaded",
                exc_info=True,
            )
            atom_array_template_chain = None
        if atom_array_template_chain is None:
            slots.append(None)
            continue

        if (
            candidate.cif_path is None
            and metadata is not None
            and letters is not None
            and not _matches_metadata(
                candidate, atom_array_template_chain, metadata, letters
            )
        ):
            logger.debug(
                f"Template structure {candidate.template_id} differs from its "
                "metadata record"
            )
            slots.append(None)
            continue

        try:
            template_slice = map_token_pos_to_template_residues(
                candidate_in_crop, atom_array_query_chain, atom_array_template_chain
            )
        except Exception:
            logger.debug(
                f"Template {candidate.template_id} could not be paired with the query",
                exc_info=True,
            )
            template_slice = None
        slots.append(template_slice)

    return slots
