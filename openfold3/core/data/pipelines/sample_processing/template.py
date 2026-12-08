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

"""Sample processing pipelines for templates."""

import logging
import sqlite3
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from biotite.structure import AtomArray

from openfold3.core.data.io.structure.ccd_sqlite import CCDLike
from openfold3.core.data.pipelines.sample_processing.template_candidates import (
    CandidateResult,
    ChainTemplateInput,
    TemplateCandidateProvider,
    TemplateChainCache,
    draw_rngs,
    query_matches,
    sample_template_candidates,
)
from openfold3.core.data.primitives.quality_control.logging_utils import (
    log_runtime_memory,
)
from openfold3.core.data.primitives.structure.template import (
    TemplateCandidate,
    TemplateSliceCollection,
    align_template_to_query,
)
from openfold3.core.data.resources.residues import MoleculeType

logger = logging.getLogger(__name__)


@log_runtime_memory(runtime_dict_key="runtime-template-proc")
def process_template_structures_of3(
    atom_array: AtomArray,
    n_templates: int,
    take_top_k: bool,
    min_n_tokens_per_chain: int,
    chain_inputs: dict[str, ChainTemplateInput],
    candidate_provider: TemplateCandidateProvider | None,
    release_date_cutoff: date | None,
    max_hits: int,
    rng: np.random.Generator | None,
    template_structure_sources: Sequence[tuple[Path, str]] = (),
    chain_cache: TemplateChainCache | None = None,
    ccd: CCDLike | None = None,
    *,
    sample_id: str | None = None,
) -> TemplateSliceCollection:
    """Template slots of every protein chain with a template input and at least
    ``min_n_tokens_per_chain`` tokens in the (cropped) atom array.

    Candidates are selected once per distinct input and drawn once per entity, so
    copies of an entity share the draw and slot order; each copy aligns the draw to
    its own residues. A failing chain gets no templates and is logged; read errors
    (OSError, sqlite3.Error) raise.
    """
    if candidate_provider is None or not chain_inputs:
        return TemplateSliceCollection(template_slices={})

    cif_assembly_cache: dict[str, tuple[Any, ...]] = {}
    letters = candidate_provider.letters
    metadata = candidate_provider.metadata
    # Template chains loaded in this sample, shared by the copies of an entity
    chain_memo: dict[tuple[Any, ...], object] = {}

    # One generator per draw key (entity), over all chain inputs, so that an
    # entity's draw depends neither on the crop nor on the other entities
    draw_keys = {
        chain_id: (
            f"{ci.entity_id}|{ci.alignment_key}"
            if ci.entity_id is not None
            else f"chain|{chain_id}"
        )
        for chain_id, ci in chain_inputs.items()
    }
    rngs = draw_rngs(rng, draw_keys.values()) if rng is not None else {}
    drawn: dict[str, list[TemplateCandidate]] = {}

    # One candidate selection per distinct input
    results: dict[tuple, CandidateResult] = {}
    template_slices = {}
    is_protein = atom_array.molecule_type_id == MoleculeType.PROTEIN
    for chain_id in np.unique(atom_array.chain_id[is_protein]):
        if chain_id not in chain_inputs:
            continue
        atom_array_query_chain = atom_array[atom_array.chain_id == chain_id]
        if len(np.unique(atom_array_query_chain.token_id)) < min_n_tokens_per_chain:
            continue
        chain_id = str(chain_id)
        chain_input = chain_inputs[chain_id]
        key, draw_key = chain_input.cache_key, draw_keys[chain_id]
        try:
            if key not in results:
                results[key] = candidate_provider.get_candidate_result(
                    chain_input, release_date_cutoff, max_hits
                )
            result = results[key]

            # One draw per entity, on its full candidate list
            if draw_key not in drawn:
                drawn[draw_key] = sample_template_candidates(
                    result.candidates, n_templates, take_top_k, rngs.get(draw_key)
                )
            sampled = drawn[draw_key]

            # The chain's residues must match its alignment's query
            if result.query_sequence is not None and not query_matches(
                atom_array_query_chain, result.query_sequence, letters
            ):
                logger.warning(
                    "Chain %s of %s does not match the query of template alignment "
                    "%s; it gets no templates",
                    chain_id,
                    sample_id,
                    chain_input.alignment_key,
                )
                sampled = []

            template_slices[chain_id] = align_template_to_query(
                sampled,
                template_structure_sources,
                ccd,
                atom_array_query_chain=atom_array_query_chain,
                cif_assembly_cache=cif_assembly_cache,
                chain_memo=chain_memo,
                chain_cache=chain_cache,
                metadata=metadata,
                letters=letters,
            )
        except (OSError, sqlite3.Error):
            raise  # possibly transient: fail the sample, as MSA read errors do
        except Exception:
            logger.exception(
                "Template processing failed for chain %s of %s", chain_id, sample_id
            )
            template_slices[chain_id] = []

    return TemplateSliceCollection(template_slices=template_slices)
