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

import json
import logging
from abc import ABC
from pathlib import Path
from typing import Any

import numpy as np
import torch
from biotite.structure import AtomArray

from openfold3.core.config.msa_pipeline_configs import MsaSampleProcessorInputTrain
from openfold3.core.data.framework.single_datasets.abstract_single import (
    SingleDataset,
    register_dataset,
)
from openfold3.core.data.io.dataset_cache import read_datacache
from openfold3.core.data.io.sequence.template_alignment import AlignmentReaderSettings
from openfold3.core.data.io.structure.ccd_sqlite import CCDLike, open_ccd
from openfold3.core.data.pipelines.featurization.conformer import (
    featurize_reference_conformers_of3,
)
from openfold3.core.data.pipelines.featurization.loss_weights import set_loss_weights
from openfold3.core.data.pipelines.featurization.msa import (
    MsaFeaturizerOF3,
    MsaFeaturizerOF3Config,
)
from openfold3.core.data.pipelines.featurization.structure import (
    featurize_target_gt_structure_of3,
)
from openfold3.core.data.pipelines.featurization.template import (
    featurize_template_structures_of3,
)
from openfold3.core.data.pipelines.sample_processing.conformer import (
    get_reference_conformer_data_of3,
)
from openfold3.core.data.pipelines.sample_processing.msa import (
    MsaSampleProcessorTrain,
)
from openfold3.core.data.pipelines.sample_processing.structure import (
    process_target_structure_of3,
)
from openfold3.core.data.pipelines.sample_processing.template import (
    process_template_structures_of3,
)
from openfold3.core.data.pipelines.sample_processing.template_candidates import (
    ChainTemplateInput,
    TemplateAlignmentLocator,
    TemplateCandidateProvider,
    check_template_resources,
    compute_release_date_cutoff,
    template_structure_mode,
)
from openfold3.core.data.primitives.permutation.mol_labels import (
    separate_cropped_and_gt,
)
from openfold3.core.data.primitives.quality_control.logging_utils import (
    log_runtime_memory,
)
from openfold3.core.data.primitives.sequence.template_hit_filter import (
    TemplateHitFilter,
    TemplateHitFilterSettings,
)
from openfold3.core.data.primitives.structure.tokenization import add_token_positions

logger = logging.getLogger(__name__)


# TODO: update docstring with inputs
@register_dataset
class BaseOF3Dataset(SingleDataset, ABC):
    """Implements a general SingleDataset for handling inputs for OF3.

    The BaseOF3Dataset dataset
    - implements a set of general class methods for processing and featurizing inputs
    for AF3
    - assigns general class attributes, including the dataset_cache property

    As required by the SingleDataset class, child classes of BaseAF3Dataset must
    - implement the __getitem__ method
    - implement the datapoint_cache property and
    - decorate the class with the register_dataset decorator.
    """

    # TODO: add typehint - currently causes circular import issues
    # dataset_config: DefaultDatasetConfigSection
    def __init__(self, dataset_config) -> None:
        """Initializes a BaseOF3Dataset.

        Args:
            dataset_config (dict):
                Input config. See openfold3/examples/pdb_sample_dataset_config.yml for
                an example.
        """
        super().__init__()
        self.name = dataset_config.name

        # Paths/IO
        self.target_structures_directory = (
            dataset_config.dataset_paths.target_structures_directory
        )
        self.target_structure_file_format = (
            dataset_config.dataset_paths.target_structure_file_format
        )
        self.alignments_directory = dataset_config.dataset_paths.alignments_directory
        self.alignment_db_directory = (
            dataset_config.dataset_paths.alignment_db_directory
        )
        self.alignment_array_directory = (
            dataset_config.dataset_paths.alignment_array_directory
        )
        if self.alignment_db_directory is not None:
            with open(self.alignment_db_directory / Path("alignment_db.index")) as f:
                self.alignment_index = json.load(f)
        else:
            self.alignment_index = None
        self.template_structures_directory = (
            dataset_config.dataset_paths.template_structures_directory
        )
        self.template_structure_array_directory = (
            dataset_config.dataset_paths.template_structure_array_directory
        )
        self.template_file_format = dataset_config.dataset_paths.template_file_format
        # Templates come from one structure source: arrays, or raw mmCIF files
        self.template_structure_mode = template_structure_mode(
            dataset_config.dataset_paths
        )
        if self.template_structure_mode == "arrays":
            self.template_structure_sources: tuple[tuple[Path, str], ...] = (
                (self.template_structure_array_directory, self.template_file_format),
            )
        elif self.template_structure_mode == "cif":
            self.template_structure_sources = (
                (self.template_structures_directory, self.template_file_format),
            )
        else:
            self.template_structure_sources = ()
        self.reference_molecule_directory = (
            dataset_config.dataset_paths.reference_molecule_directory
        )

        self.use_roda_monomer_format = (
            dataset_config.dataset_paths.use_roda_monomer_format
        )

        # MSA pipeline
        self.msa_settings = dataset_config.msa
        self.msa_sample_processor_train = MsaSampleProcessorTrain(
            config=self.msa_settings,
            alignment_array_directory=self.alignment_array_directory,
            alignment_db_directory=self.alignment_db_directory,
            alignment_index=self.alignment_index,
            alignments_directory=self.alignments_directory,
            use_roda_monomer_format=self.use_roda_monomer_format,
        )
        self.msa_featurizer_of3 = MsaFeaturizerOF3(
            config=MsaFeaturizerOF3Config(
                max_rows=self.msa_settings.max_rows,
                max_rows_paired=self.msa_settings.max_rows_paired,
                subsample_with_bands=self.msa_settings.subsample_with_bands,
            )
        )

        # Dataset/datapoint cache
        # TODO: rename dataset_cache_file to dataset_cache_path to signal that it can be
        # a directory or a file
        # TODO: potentially expose the LMDB database encoding types
        self._dataset_cache_file = dataset_config.dataset_paths.dataset_cache_file
        self.dataset_cache = read_datacache(self._dataset_cache_file)

        self.datapoint_cache = {}

        # Only used if template structures are not preprocessed
        # Lazy-loaded so the dataset is picklable (forkserver)
        self._ccd: CCDLike | None = None
        self._ccd_file = (
            dataset_config.dataset_paths.ccd_file
            if dataset_config.dataset_paths.template_structures_directory is not None
            else None
        )

        # Template candidates are selected online from the template alignments. The
        # template files are checked here, once, in the process that builds the
        # dataset; workers open them on first use
        self.template_candidate_provider = self._build_template_candidate_provider(
            dataset_config
        )

        # Dataset configuration
        # n_tokens can be set in the getitem method separately for each sample using
        # the output of create_target_structure_features
        self.crop = dataset_config.crop.model_dump()
        self.loss = dataset_config.loss.model_dump()
        self.template = dataset_config.template

        # Misc
        self.single_moltype = None
        self.debug_mode = dataset_config.debug_mode

    @property
    def ccd(self) -> CCDLike | None:
        if self._ccd is None and self._ccd_file is not None:
            self._ccd = open_ccd(self._ccd_file)
        return self._ccd

    def _build_template_candidate_provider(
        self, dataset_config: Any
    ) -> TemplateCandidateProvider | None:
        """The template candidate provider of the dataset, or None without
        templates."""
        # Imported here: the config module imports the data module
        from openfold3.projects.of3_all_atom.config.dataset_configs import (
            TEMPLATE_ALIGNMENT_FILENAMES,
        )

        paths = dataset_config.dataset_paths
        template = dataset_config.template
        mode = self.template_structure_mode
        # The config requires all template paths or none
        if mode is None:
            return None

        check_template_resources(paths, mode)
        return TemplateCandidateProvider(
            locator=TemplateAlignmentLocator(
                store_path=paths.template_alignment_db_path,
                root=paths.template_alignment_directory,
                filenames=TEMPLATE_ALIGNMENT_FILENAMES,
            ),
            metadata_paths=[paths.template_metadata_path],
            filter=TemplateHitFilter(
                TemplateHitFilterSettings(**template.filter.model_dump()),
                structure_mode=mode,
            ),
            reader_settings=AlignmentReaderSettings(
                require_query=True, empty_requires_marker=True
            ),
            cache_settings=template.cache,
        )

    def _template_chain_inputs(self, pdb_id: str) -> dict[str, ChainTemplateInput]:
        """The template input of each chain with an alignment representative (only
        protein chains get templates)."""
        fields = self.fetch_fields_for_chains(
            pdb_id=pdb_id,
            fields=["alignment_representative_id", "entity_id"],
            # Monomer chain data has no entity ID
            defaults=[None, 1],
        )
        return {
            chain_id: ChainTemplateInput(
                alignment_key=chain_fields["alignment_representative_id"],
                entity_id=int(chain_fields["entity_id"]),
            )
            for chain_id, chain_fields in fields.items()
            if chain_fields["alignment_representative_id"] is not None
        }

    @log_runtime_memory(runtime_dict_key="runtime-create-structure-features")
    def create_structure_features(
        self,
        pdb_id: str,
        preferred_chain_or_interface: str | list[str, str] | None,
        return_full_atom_array: bool,
        return_crop_strategy: bool,
    ) -> tuple[dict, AtomArray | torch.Tensor]:
        """Creates the target structure features."""

        # Processed ground-truth structure with added annotations and masks
        atom_array_gt, crop_strategy, self.n_tokens = process_target_structure_of3(
            target_structures_directory=self.target_structures_directory,
            pdb_id=pdb_id,
            crop_config=self.crop,
            preferred_chain_or_interface=preferred_chain_or_interface,
            structure_format=self.target_structure_file_format,
            per_chain_metadata=self.dataset_cache.structure_data[pdb_id].chains,
            use_roda_monomer_format=self.use_roda_monomer_format,
        )

        # Processed reference conformers
        processed_reference_molecules = get_reference_conformer_data_of3(
            atom_array=atom_array_gt,
            per_chain_metadata=self.dataset_cache.structure_data[pdb_id].chains,
            reference_mol_metadata=self.dataset_cache.reference_molecule_data,
            reference_mol_dir=self.reference_molecule_directory,
        )

        if return_full_atom_array:
            atom_array_full = atom_array_gt.copy()

        # Apply crop and subset GT to only contain the atoms that are symmetry-related
        # to atoms in the crop and necessary for the permutation alignment
        atom_array_cropped, atom_array_gt = separate_cropped_and_gt(
            atom_array_gt=atom_array_gt,
            crop_strategy=crop_strategy,
            processed_ref_mol_list=processed_reference_molecules,
        )

        # Necessary positional indices for MSA and template processing
        add_token_positions(atom_array_cropped)

        # Compute target and ground-truth structure features
        target_structure_features = featurize_target_gt_structure_of3(
            atom_array=atom_array_cropped,
            atom_array_gt=atom_array_gt,
            n_tokens=self.n_tokens,
        )

        # Compute reference conformer features
        reference_conformer_features = featurize_reference_conformers_of3(
            processed_ref_mol_list=processed_reference_molecules
        )

        # Wrap up features
        # TODO: is there a reason to return atom_array_gt?
        target_structure_data = {
            "atom_array_gt": atom_array_gt,
            "atom_array_cropped": atom_array_cropped,
            "target_structure_features": target_structure_features,
            "reference_conformer_features": reference_conformer_features,
        }

        if return_full_atom_array:
            target_structure_data["atom_array"] = atom_array_full

        if return_crop_strategy:
            target_structure_data["crop_strategy"] = crop_strategy

        return target_structure_data

    @log_runtime_memory(runtime_dict_key="runtime-create-msa-features")
    def create_msa_features(self, pdb_id: str, atom_array: AtomArray) -> dict:
        """Creates the MSA features."""

        input = MsaSampleProcessorInputTrain.create_from_dataset_cache_entry(
            dataset_cache_entry=self.dataset_cache.structure_data[pdb_id],
            atom_array=atom_array,
            default_moltype=self.single_moltype,
            default_alignment_representative_id=None,
        )
        msa_array_collection = self.msa_sample_processor_train(input=input)

        msa_features = self.msa_featurizer_of3(
            atom_array=atom_array,
            msa_array_collection=msa_array_collection,
            n_tokens=self.n_tokens,
        )

        return msa_features

    @log_runtime_memory(runtime_dict_key="runtime-create-template-features")
    def create_template_features(self, pdb_id: str, atom_array: AtomArray) -> dict:
        """Creates the template features."""
        template = self.template
        provider = self.template_candidate_provider
        take_top_k = template.take_top_k
        max_hits = template.n_templates if take_top_k else template.max_hits
        # Exactly one draw from the (per-datapoint seeded) global random state, made
        # first, so that the draws do not depend on anything below
        rng = (
            np.random.default_rng(np.random.randint(0, 2**63 - 1, dtype=np.int64))
            if provider is not None and not take_top_k and template.n_templates > 0
            else None
        )
        chain_inputs, cutoff = {}, None
        if provider is not None:
            # The structure's release date is read only if the cutoff needs it
            query_date = (
                getattr(self.dataset_cache.structure_data[pdb_id], "release_date", None)  # type: ignore[attr-defined]
                if template.min_release_date_diff_days is not None
                else None
            )
            cutoff = compute_release_date_cutoff(
                query_date,
                template.max_release_date,
                template.min_release_date_diff_days,
            )
            chain_inputs = self._template_chain_inputs(pdb_id)

        template_slice_collection = process_template_structures_of3(
            atom_array=atom_array,
            n_templates=template.n_templates,
            take_top_k=take_top_k,
            min_n_tokens_per_chain=template.min_n_tokens_per_chain,
            chain_inputs=chain_inputs,
            candidate_provider=provider,
            release_date_cutoff=cutoff,
            max_hits=max_hits,
            rng=rng,
            template_structure_sources=self.template_structure_sources,
            ccd=self.ccd,
            sample_id=pdb_id,
        )

        template_features = featurize_template_structures_of3(
            template_slice_collection=template_slice_collection,
            n_templates=template.n_templates,
            n_tokens=self.n_tokens,
            letter_table=provider.letters if provider is not None else None,
            sample_id=pdb_id,
        )

        return template_features

    def create_loss_features(self, pdb_id: str) -> dict:
        """Creates the loss features."""

        loss_features = {}
        loss_features["loss_weights"] = set_loss_weights(
            self.loss,
            getattr(self.dataset_cache.structure_data[pdb_id], "resolution", None),
        )
        return loss_features

    @log_runtime_memory(runtime_dict_key="runtime-create-all-features")
    def create_all_features(
        self,
        pdb_id: str,
        preferred_chain_or_interface: str | list[str, str] | None,
        return_atom_arrays: bool,
        return_crop_strategy: bool,
    ) -> dict:
        """Creates all features for a single datapoint."""

        sample_data = {"features": {}}

        # Target & GT structure and conformer features
        target_structure_data = self.create_structure_features(
            pdb_id,
            preferred_chain_or_interface,
            return_atom_arrays,
            return_crop_strategy,
        )
        sample_data["features"].update(
            target_structure_data["target_structure_features"]
        )
        sample_data["features"].update(
            target_structure_data["reference_conformer_features"]
        )

        # MSA features
        msa_features = self.create_msa_features(
            pdb_id,
            target_structure_data["atom_array_cropped"],
        )
        sample_data["features"].update(msa_features)

        # Template features
        template_features = self.create_template_features(
            pdb_id, target_structure_data["atom_array_cropped"]
        )
        sample_data["features"].update(template_features)

        # Loss switches
        loss_features = self.create_loss_features(pdb_id)
        sample_data["features"].update(loss_features)

        if return_atom_arrays:
            sample_data["atom_array"] = target_structure_data["atom_array"]
            sample_data["atom_array_gt"] = target_structure_data["atom_array_gt"]
            sample_data["atom_array_cropped"] = target_structure_data[
                "atom_array_cropped"
            ]
        if return_crop_strategy:
            sample_data["crop_strategy"] = target_structure_data["crop_strategy"]

        return sample_data

    def fetch_fields_for_chains(
        self, pdb_id: str, fields: list[str], defaults: list[Any]
    ) -> dict[str, Any]:
        """Fetches values for fields for all chains of a PDB entry in the cache.

        Requires the dataset cache to contain the structure_data field storing metadata
        per sample.

        Args:
            pdb_id (str):
                The PDB ID of the target structure.
            fields (list[str]):
                List of fields to fetch for all chains.
            defaults (list[Any]):
                List of default values for the fields if they are not found in the
                cache. Values for ALL chains are set to this value if the field is not
                found.

        Returns:
            dict[str, Any]:
                Dictionary containing the fetched values for the fields for all chains.
        """
        if len(fields) != len(defaults):
            raise ValueError("Fields and defaults must have the same length.")

        assembly_data = {}

        for chain_id, chain_data in self.dataset_cache.structure_data[
            pdb_id
        ].chains.items():
            assembly_data[chain_id] = {}
            for field, default in zip(fields, defaults, strict=True):
                if hasattr(chain_data, field):
                    assembly_data[chain_id][field] = getattr(chain_data, field)
                else:
                    assembly_data[chain_id][field] = default

        return assembly_data

    def __getitem__(
        self, index: int
    ) -> dict[str : torch.Tensor | dict[str, torch.Tensor]]:
        """Getitem method to be implemented by child classes."""

        raise NotImplementedError("Missing __getitem__ method.")

    def __len__(self):
        return len(self.datapoint_cache)
