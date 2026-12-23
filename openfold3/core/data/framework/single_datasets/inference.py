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

"""
Inference class template for first inference pipeline prototype.
"""

import functools
import itertools
import logging
import random
import traceback

import numpy as np
import pandas as pd
import torch
from biotite.structure import AtomArray
from torch.utils.data import Dataset

from openfold3.core.config.msa_pipeline_configs import MsaSampleProcessorInputInference
from openfold3.core.data.framework.single_datasets.abstract_single import (
    register_dataset,
)
from openfold3.core.data.framework.single_datasets.dataset_utils import (
    pad_to_world_size,
)
from openfold3.core.data.io.sequence.template_alignment import AlignmentReaderSettings
from openfold3.core.data.io.structure.ccd_sqlite import open_ccd
from openfold3.core.data.pipelines.featurization.conformer import (
    featurize_reference_conformers_of3,
)
from openfold3.core.data.pipelines.featurization.msa import (
    MsaFeaturizerOF3,
    MsaFeaturizerOF3Config,
)
from openfold3.core.data.pipelines.featurization.pocket_constraints import (
    create_pocket_sampling_features,
)
from openfold3.core.data.pipelines.featurization.structure import (
    featurize_structure_of3,
)
from openfold3.core.data.pipelines.featurization.template import (
    featurize_template_structures_of3,
)
from openfold3.core.data.pipelines.preprocessing.template_inference import (
    ArraysOnlyMetadataView,
    chain_template_input,
    effective_max_hits,
    user_set,
)
from openfold3.core.data.pipelines.sample_processing.conformer import (
    ProcessedReferenceMolecule,
)
from openfold3.core.data.pipelines.sample_processing.msa import (
    MsaSampleProcessorInference,
)
from openfold3.core.data.pipelines.sample_processing.template import (
    process_template_structures_of3,
)
from openfold3.core.data.pipelines.sample_processing.template_candidates import (
    ChainTemplateInput,
    TemplateAlignmentLocator,
    TemplateCandidateProvider,
    compute_release_date_cutoff,
)
from openfold3.core.data.primitives.sequence.template_hit_filter import (
    TemplateHitFilter,
    TemplateHitFilterSettings,
)
from openfold3.core.data.primitives.structure.query import (
    StructureWithReferenceMolecules,
    structure_with_ref_mols_from_query,
)
from openfold3.core.data.primitives.structure.tokenization import (
    add_token_positions,
    get_token_count,
    tokenize_atom_array,
)
from openfold3.projects.of3_all_atom.config.inference_query_format import (
    Query,
)

logger = logging.getLogger(__name__)


@register_dataset
class InferenceDataset(Dataset):
    """Dataset class for running inference on a set of queries."""

    # TODO: Can accept a dataset_config here if we want
    def __init__(
        self,
        dataset_config,  # type : DefaultDatasetConfigSection
        world_size: int | None = None,
    ) -> None:
        """Initializes the InferenceDataset."""
        super().__init__()
        self.query_set = dataset_config.query_set
        self.query_cache = self.query_set.queries

        self.seeds: list = dataset_config.seeds
        self.skip_datapoints = set(dataset_config.skip_datapoints)
        self.world_size = world_size

        # Main alignments
        self.msa_settings = dataset_config.msa
        self.msa_sample_processor_inference = MsaSampleProcessorInference(
            config=self.msa_settings
        )
        self.msa_featurizer_of3 = MsaFeaturizerOF3(
            config=MsaFeaturizerOF3Config(
                max_rows=self.msa_settings.max_rows,
                max_rows_paired=self.msa_settings.max_rows_paired,
                subsample_with_bands=self.msa_settings.subsample_with_bands,
            )
        )

        # Pocket sampling
        self.pocket_sampling_settings = dataset_config.pocket_sampling

        # CCD SQLite, or biotite's bundled CCD if unset. Only the meta row is read
        # here; components are read on first lookup and only the path is pickled
        self.ccd = open_ccd(dataset_config.ccd_file_path)

        # Templates, selected online from the template inputs prepared by
        # prepare_data (prepare_inference_template_inputs)
        self.template_settings = dataset_config.template
        self.template_preprocessor_settings = (
            dataset_config.template_preprocessor_settings
        )
        self.use_templates = dataset_config.use_templates
        self._init_templates()

        # Create individual datapoint cache (allows rerunning the same query with
        # different seeds)
        self.create_datapoint_cache()

    def _init_templates(self) -> None:
        """Sets up the template structure sources and the candidate provider."""
        template = self.template_settings
        tps = self.template_preprocessor_settings
        user_arrays = tps.structure_array_directory
        user_structures = user_set(tps, "structure_directory")
        structure_format = tps.structure_file_format
        # Structure arrays first, then mmCIF files (the order records were built in)
        self.template_structure_sources = tuple(
            (directory, file_format)
            for directory, file_format in (
                (user_arrays, "npz"),
                (tps.run_structure_array_directory, "npz"),
                (user_structures, structure_format),
                (tps.run_structure_directory, structure_format),
            )
            if directory is not None
        )
        if not self.use_templates:
            self.template_candidate_provider = None
            return

        metadata_paths = [
            path
            for path in (tps.metadata_path, tps.run_metadata_path)
            if path is not None
        ]
        self.template_candidate_provider = TemplateCandidateProvider(
            locator=TemplateAlignmentLocator(),
            metadata_paths=metadata_paths,
            filter=TemplateHitFilter(
                TemplateHitFilterSettings(**template.filter.model_dump()),
                structure_mode=None,
            ),
            reader_settings=AlignmentReaderSettings(),
            cache_settings=template.cache,
            cif_direct_min_score=tps.cif_direct_min_score,
            # Global records count as available only through the global arrays
            global_metadata_view=(
                functools.partial(
                    ArraysOnlyMetadataView, arrays_configured=user_arrays is not None
                )
                if tps.metadata_path is not None
                else None
            ),
            ccd_file_path=tps.ccd_file_path,
            letters_from_ccd=tps.metadata_path is None,
        )

    def create_datapoint_cache(self) -> None:
        qids = self.query_cache.keys()

        # Order by total sequence length (excluding ligands) so that the run times
        # are more consistent across GPUs
        query_len_map = {}
        for k, v in self.query_cache.items():
            total_poly_seq_len = sum(
                [
                    len(c.sequence) * len(c.chain_ids) if c.sequence is not None else 0
                    for c in v.chains
                ]
            )
            query_len_map[k] = total_poly_seq_len

        qids = sorted(
            qids,
            key=lambda q: query_len_map[q],
        )

        qid_values, seed_values = zip(
            *[
                (q, s)
                for q, s in itertools.product(qids, self.seeds)
                if (q, s) not in self.skip_datapoints
            ],
            strict=True,
        )

        _datapoint_cache = pd.DataFrame(
            {
                "query_id": qid_values,
                "seed": seed_values,
            }
        )

        self.datapoint_cache = pad_to_world_size(_datapoint_cache, self.world_size)

    @staticmethod
    def get_structure_with_ref_mols(
        query: Query, rng: random.Random | None = None
    ) -> StructureWithReferenceMolecules:
        """Creates a preprocessed AtomArray and reference molecules from the query.

        Parses the Query object into a full AtomArray and processed reference molecules
        (RDKit mol objects with atom names and computed conformers) matching the
        molecule components in the query. The returned AtomArray follows the chain IDs
        given in the Query object. If a chain specifies multiple chain IDs, repeated
        identical chains with those IDs will be constructed and given the same entity
        ID. Residue names will be inferred from the sequence or CCD codes. SMILES
        ligands use an explicit ``ligand_name`` when provided and otherwise retain
        their deterministic ``LIG0``, ``LIG1``, ... defaults.

        Additionally, this method adds tokenization information (token IDs) and token
        positions to the AtomArray, which are required by other functions in the
        featurization pipeline.

        Args:
            query (Query):
                The Query object containing the chains to construct the structure from.
            rng (random.Random | None):
                Conformer generation seed source; defaults to the ambient stdlib RNG.

        Returns:
            StructureWithReferenceMolecules:
                A named tuple containing the tokenized AtomArray and a list of processed
                reference molecules.
        """
        # Gets AtomArray and processed reference molecules with conformers
        atom_array, processed_reference_molecules = structure_with_ref_mols_from_query(
            query=query,
            rng=rng,
        )

        # Add token-related IDs
        tokenize_atom_array(atom_array)
        add_token_positions(atom_array)

        return StructureWithReferenceMolecules(
            atom_array, processed_reference_molecules
        )

    def create_structure_features(
        self,
        atom_array: AtomArray,
        processed_reference_molecules: list[ProcessedReferenceMolecule],
        n_tokens: int,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Creates the target structure features."""

        target_structure_features = featurize_structure_of3(
            atom_array=atom_array,
            n_tokens=n_tokens,
            is_gt=False,
            add_perm_features=False,
        )

        # Compute reference conformer features
        reference_conformer_features = featurize_reference_conformers_of3(
            processed_ref_mol_list=processed_reference_molecules,
            add_ref_space_uid_to_perm=False,
            generator=generator,
        )

        # Wrap up features
        structure_features = target_structure_features | reference_conformer_features

        return structure_features

    def create_msa_features(self, query, atom_array, n_tokens) -> dict:
        """Creates the MSA features."""

        # Create MSA precursor input
        input = MsaSampleProcessorInputInference.create_from_inference_query_entry(
            inference_query=query
        )
        msa_array_collection = self.msa_sample_processor_inference(input=input)

        msa_features = self.msa_featurizer_of3(
            atom_array=atom_array,
            msa_array_collection=msa_array_collection,
            n_tokens=n_tokens,
        )

        return msa_features

    def create_template_features(
        self,
        query: Query,
        atom_array: AtomArray,
        n_tokens: int,
        rng: random.Random | None = None,
    ) -> dict:
        """Creates the template features (no network access)."""
        template = self.template_settings
        tps = self.template_preprocessor_settings
        provider = self.template_candidate_provider

        chain_inputs: dict[str, ChainTemplateInput] = {}
        if provider is not None:
            for chain in query.chains:
                chain_input = chain_template_input(chain, tps)
                if chain_input is not None:
                    chain_inputs.update(dict.fromkeys(chain.chain_ids, chain_input))

        template_slice_collection = process_template_structures_of3(
            atom_array=atom_array,
            n_templates=template.n_templates,
            take_top_k=template.take_top_k,
            min_n_tokens_per_chain=template.min_n_tokens_per_chain,
            chain_inputs=chain_inputs,
            candidate_provider=provider,
            release_date_cutoff=compute_release_date_cutoff(
                None,
                template.max_release_date,
                template.min_release_date_diff_days,
            ),
            max_hits=effective_max_hits(template),
            # One draw from the datapoint's generator (or numpy's global one)
            rng=(
                None
                if template.take_top_k or template.n_templates == 0 or provider is None
                else np.random.default_rng(
                    rng.getrandbits(63)
                    if rng is not None
                    else np.random.randint(0, 2**63 - 1, dtype=np.int64)
                )
            ),
            template_structure_sources=self.template_structure_sources,
            chain_cache=provider.chain_cache if provider is not None else None,
            ccd=self.ccd,
            sample_id=query.query_name,
        )

        # Featurization
        template_features = featurize_template_structures_of3(
            template_slice_collection=template_slice_collection,
            n_templates=template.n_templates,
            n_tokens=n_tokens,
            letter_table=provider.letters if provider is not None else None,
            sample_id=query.query_name,
        )

        return template_features

    def _pocket_sampling_features(
        self,
        query: Query,
        atom_array: AtomArray,
        processed_reference_molecules: list[ProcessedReferenceMolecule],
    ) -> dict:
        """Features for in-memory pocket proposal/refinement."""
        return create_pocket_sampling_features(
            query=query,
            atom_array=atom_array,
            processed_reference_molecules=processed_reference_molecules,
            settings=self.pocket_sampling_settings,
        )

    def create_all_features(
        self,
        query: Query,
        rng: random.Random | None = None,
        generator: torch.Generator | None = None,
    ) -> dict:
        """Creates all features for a single datapoint.

        ``rng`` and ``generator`` seed the two draws reached on the default
        configuration: RDKit conformer generation (stdlib) and reference-coordinate
        augmentation (torch). ``None`` falls back to the ambient generators.

        The numpy draw under ``msa.subsample_main=True`` is not threaded; it defaults
        off for inference, so overriding it makes that draw depend on ambient numpy
        state again. Template draws (``template.take_top_k=False``) use ``rng``.
        """

        features = {}

        # Create initial AtomArray and ReferenceMolecules from query entry
        structure_objs = self.get_structure_with_ref_mols(
            query=query,
            rng=rng,
        )
        preprocessed_atom_array, processed_reference_molecules = structure_objs

        # TODO: At some point, think about a cleaner way to pass this through the model
        # runner than as a pseudo-feature
        features["atom_array"] = preprocessed_atom_array
        n_tokens = get_token_count(preprocessed_atom_array)

        # Target structure and conformer features
        structure_features = self.create_structure_features(
            atom_array=preprocessed_atom_array,
            processed_reference_molecules=processed_reference_molecules,
            n_tokens=n_tokens,
            generator=generator,
        )
        features.update(structure_features)

        # MSA features
        msa_features = self.create_msa_features(
            query, preprocessed_atom_array, n_tokens
        )
        features.update(msa_features)

        # Template features
        template_features = self.create_template_features(
            query, preprocessed_atom_array, n_tokens, rng=rng
        )
        features.update(template_features)

        features.update(
            self._pocket_sampling_features(
                query=query,
                atom_array=preprocessed_atom_array,
                processed_reference_molecules=processed_reference_molecules,
            )
        )

        return features

    def __getitem__(
        self, index: int
    ) -> dict[str : torch.Tensor | dict[str, torch.Tensor]]:
        # Get query ID and seed information
        datapoint = self.datapoint_cache.iloc[index]
        query_id = datapoint["query_id"]
        query = self.query_cache[query_id]
        seed = datapoint["seed"]
        is_repeated_sample = bool(datapoint["repeated_sample"])

        # Per-datapoint streams, so feature creation never mutates global RNG state.
        rng = random.Random(int(seed))
        generator = torch.Generator().manual_seed(int(seed))

        try:
            features = self.create_all_features(query, rng=rng, generator=generator)
            features["query_id"] = query_id
            features["seed"] = torch.tensor([seed])
            features["repeated_sample"] = torch.tensor(
                [is_repeated_sample], dtype=torch.bool
            )
            features["valid_sample"] = torch.tensor([True], dtype=torch.bool)

            return features
        except Exception as e:
            tb = traceback.format_exc()
            logger.warning(
                "-" * 40
                + "\n"
                + f"Failed to process {query_id} with preferred"
                + f"Exception type: {type(e).__name__}\nTraceback: {tb}"
                + "-" * 40
            )
            features = {
                "query_id": query_id,
                "repeated_sample": torch.tensor([is_repeated_sample], dtype=torch.bool),
                "valid_sample": torch.tensor([False], dtype=torch.bool),
            }

            return features

    def __len__(self):
        return len(self.datapoint_cache)
