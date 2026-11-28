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
Dataset configuration for all atom project.

Each dataset has a base DatasetConfig section, which includes:
- dataset_cache_path (train) or inference_query_set (inference): Collection or Path to
    a collection containing the dataset's contents
- Settings for the pytorch.Dataset construction
    e.g. MSASettings, TemplateSettings
    For training datasets, this also includes LossConfig and CropSettings.

The DatasetConfig is wrapped in a DatasetSpec model, which contains additional fields:
    `name`, `dataset_class`, `mode`, and `weight`.
These fields are parsed by the DataModule to create the appropriate Dataset class.

"""

import warnings
from collections.abc import Callable
from datetime import date
from typing import Any, TypeVar

from pydantic import (
    BaseModel,
    DirectoryPath,
    Field,
    FilePath,
    SerializeAsAny,
    field_validator,
    model_validator,
)
from pydantic import ConfigDict as PydanticConfigDict

from openfold3.core.config.config_utils import (
    CCDPathOrNone,
    DirectoryPathOrNone,
    FilePathOrNone,
)
from openfold3.core.config.pocket_sampling_config import PocketSamplingSettings
from openfold3.core.data.framework.data_module import DatasetMode, DatasetSpec
from openfold3.core.data.pipelines.preprocessing.template import (
    TemplatePreprocessorSettings,
)
from openfold3.projects.of3_all_atom.config.dataset_config_components import (
    ChainCroppedCropSettings,
    CropSettings,
    DistillationLossConfig,
    InferenceMSASettings,
    InferenceTemplateSettings,
    LossConfig,
    MonomerCropSettings,
    MSASettings,
    SampleWeights,
    TemplateCacheSettings,
    TemplateSettings,
    ValidationCropSettings,
)
from openfold3.projects.of3_all_atom.config.inference_query_format import (
    InferenceQuerySet,
)

# Template alignment file names tried, in order, in each
# <template_alignment_directory>/<alignment_representative_id>/ directory
TEMPLATE_ALIGNMENT_FILENAMES = (
    "hmm_output.sto.zst",
    "hmm_output.sto",
    "hmm_output.a3m.zst",
    "hmm_output.a3m",
)

# Template selection cutoff of the PDB distillation and validation sets and of
# inference
_CUTOFF_2021 = date(2021, 9, 30)


class TrainingDatasetPaths(BaseModel):
    """Dataset paths used by each dataset.

    Template inputs:
        template_alignment_db_path:
            SQLite store of the template alignments of all alignment representatives
            (PDB datasets).
        template_alignment_directory:
            Directory of raw template alignments, one
            ``<alignment_representative_id>/<file name>`` per representative (monomer
            datasets). Set this or ``template_alignment_db_path``. The file names
            ``TEMPLATE_ALIGNMENT_FILENAMES`` are tried in order.
        template_metadata_path:
            SQLite index of the template chains' release dates, sequences and resolved
            residues.
        template_structure_array_directory, template_structures_directory:
            Template structures, as structure arrays or as mmCIF files; set one.

    Templates are used iff an alignment source, the metadata index and a structure
    directory are all set. Setting the removed ``template_cache_directory``, to any
    value, is an error.
    """

    dataset_cache_file: FilePath | DirectoryPath
    alignments_directory: DirectoryPathOrNone = None
    alignment_db_directory: DirectoryPathOrNone = None
    alignment_array_directory: DirectoryPathOrNone = None
    target_structures_directory: DirectoryPath
    target_structure_file_format: str
    reference_molecule_directory: DirectoryPath
    template_alignment_db_path: FilePathOrNone = None
    template_alignment_directory: DirectoryPathOrNone = None
    template_metadata_path: FilePathOrNone = None
    template_structures_directory: DirectoryPathOrNone = None
    template_structure_array_directory: DirectoryPathOrNone = None
    template_file_format: str | None = None
    ccd_file: CCDPathOrNone = None
    use_roda_monomer_format: bool = False

    @model_validator(mode="before")
    @classmethod
    def _reject_template_cache_directory(cls, data: Any) -> Any:
        if isinstance(data, dict) and "template_cache_directory" in data:
            raise ValueError(
                "template_cache_directory is no longer supported: preprocessed "
                "template caches are not read any more. Remove it and set "
                "template_alignment_db_path (PDB datasets) or "
                "template_alignment_directory (monomer datasets), "
                "template_metadata_path and template_structure_array_directory."
            )
        return data

    @model_validator(mode="after")
    def _validate_alignment_paths(self):
        path_values = [
            self.alignments_directory,
            self.alignment_db_directory,
            self.alignment_array_directory,
        ]
        existing_paths = [p for p in path_values if p is not None]
        if len(existing_paths) != 1:
            raise ValueError(
                f"Exactly one path in set of alignment paths should exist."
                f" Found {existing_paths} exist."
            )
        return self

    @model_validator(mode="after")
    def _validate_template_paths(self):
        if (
            self.template_alignment_db_path is not None
            and self.template_alignment_directory is not None
        ):
            raise ValueError(
                "Set one of template_alignment_db_path (SQLite alignment store) and "
                "template_alignment_directory (raw alignments), not both."
            )

        if (
            self.template_structures_directory is not None
            and self.template_structure_array_directory is not None
        ):
            raise ValueError(
                "Only one template path should be provided. "
                f"Found {self.template_structures_directory} "
                f"and {self.template_structure_array_directory}."
            )

        template_inputs = {
            "an alignment source (template_alignment_db_path or "
            "template_alignment_directory)": (
                self.template_alignment_db_path is not None
                or self.template_alignment_directory is not None
            ),
            "template_metadata_path": self.template_metadata_path is not None,
            "a structure directory (template_structure_array_directory or "
            "template_structures_directory)": (
                self.template_structure_array_directory is not None
                or self.template_structures_directory is not None
            ),
        }
        if not any(template_inputs.values()):
            warnings.warn(
                "No template paths provided. "
                "Templates will not be used for this dataset.",
                stacklevel=2,
            )
        elif not all(template_inputs.values()):
            missing = [name for name, given in template_inputs.items() if not given]
            raise ValueError(
                "Incomplete template paths: templates need an alignment source, "
                "template_metadata_path and a structure directory; missing "
                f"{'; '.join(missing)}. Set all of them, or none for no templates."
            )

        if (
            self.template_structures_directory is not None
            and self.template_file_format not in ["cif", "pdb"]
        ):
            raise ValueError(
                f"template_file_format must be one of: cif, pdb. "
                f"Got: {self.template_file_format}"
            )

        if (
            self.template_structure_array_directory is not None
            and self.template_file_format not in ["pkl", "npz"]
        ):
            raise ValueError(
                f"template_file_format must be one of: pkl, npz. "
                f"Got: {self.template_file_format}"
            )

        # Raw template structures are read as mmCIF files only
        if (
            self.template_structures_directory is not None
            and self.template_file_format != "cif"
        ):
            raise ValueError(
                "Template structures read from template_structures_directory "
                "must be mmCIF files (template_file_format: cif), got "
                f"{self.template_file_format!r}."
            )

        return self


class DefaultDatasetConfigSection(BaseModel):
    """Base configuration settings for all atom datasets.

    Datasets for this project are defined in
      `openfold3.core.data.framework.single_datasets`

    This BaseModel only defines the "config" section for the dataset inputs.
    The full dataset class specification is provided in TrainingDatasetSpec,
      and contains this BaseModel as a section.

    A separate subclass is created for each dataset type below and
    added to the DatasetConfigRegistry.
        - WeightedPDBConfig
        - ProteinMonomerDistillationConfig
        - DisorderedPDBConfig
        - ValidationPDBConfig
    """

    model_config = PydanticConfigDict(extra="forbid")
    name: str
    debug_mode: bool = False
    sample_in_order: bool = False
    dataset_paths: TrainingDatasetPaths
    msa: MSASettings = MSASettings()
    template: TemplateSettings = TemplateSettings()
    crop: CropSettings = CropSettings()
    loss: LossConfig = LossConfig()


class DatasetConfigRegistry:
    _registry = {}

    @classmethod
    def register(cls, name: str, config: type[DefaultDatasetConfigSection]) -> None:
        cls._registry[name] = config

    @classmethod
    def get(cls, name: str) -> type[DefaultDatasetConfigSection]:
        config_class = cls._registry.get(name)
        if not config_class:
            raise ValueError(
                f"{name} was not found in the dataset registry,"
                f"available config types are are {cls._registry.keys()}"
            )
        return config_class


DATASET_CONFIG_REGISTRY = DatasetConfigRegistry()


_ConfigT = TypeVar("_ConfigT", bound=type[DefaultDatasetConfigSection])


def register_dataset_config(name: str) -> Callable[[_ConfigT], _ConfigT]:
    """Helper decorator function to label datasets."""

    def _decorator(config_class: _ConfigT) -> _ConfigT:
        DATASET_CONFIG_REGISTRY.register(name=name, config=config_class)
        return config_class

    return _decorator


### Configuration defaults for each dataset class


@register_dataset_config("WeightedPDBDataset")
class WeightedPDBConfig(DefaultDatasetConfigSection):
    template: TemplateSettings = TemplateSettings(min_release_date_diff_days=60)
    crop: ChainCroppedCropSettings = ChainCroppedCropSettings()
    sample_weights: SampleWeights = SampleWeights()


@register_dataset_config("ProteinMonomerDataset")
class ProteinMonomerConfig(DefaultDatasetConfigSection):
    sample_in_order: bool = True
    template: TemplateSettings = TemplateSettings(max_release_date=date(2018, 4, 30))
    crop: MonomerCropSettings = MonomerCropSettings()
    loss: DistillationLossConfig = DistillationLossConfig()


@register_dataset_config("RNAMonomerDataset")
class RNAMonomerConfig(DefaultDatasetConfigSection):
    crop: MonomerCropSettings = MonomerCropSettings()
    loss: DistillationLossConfig = DistillationLossConfig()


@register_dataset_config("DisorderedPDBDataset")
class DisorderedPDBConfig(DefaultDatasetConfigSection):
    template: TemplateSettings = TemplateSettings(max_release_date=_CUTOFF_2021)
    crop: ChainCroppedCropSettings = ChainCroppedCropSettings()
    sample_weights: SampleWeights = SampleWeights()
    disable_non_protein_diffusion_weights: bool = True
    loss: DistillationLossConfig = DistillationLossConfig()


@register_dataset_config("ValidationPDBDataset")
class ValidationPDBConfig(DefaultDatasetConfigSection):
    crop: ValidationCropSettings = ValidationCropSettings()
    msa: InferenceMSASettings = InferenceMSASettings()
    template: InferenceTemplateSettings = InferenceTemplateSettings(
        max_release_date=_CUTOFF_2021
    )


class TrainingDatasetSpec(DatasetSpec):
    """Full dataset specification for all atom style projects.

    A list of these configurations can be provided to
    `core.data.framework.data_module` to create
    `torch.Datasets` needed for all atom training.

    The correct DatasetConfig to use for each dataset will be inferred
      from the `dataset_class` argument.
    """

    name: str
    dataset_class: str
    mode: DatasetMode
    weight: float | None = None
    config: SerializeAsAny[BaseModel] = Field(
        default_factory=lambda: DefaultDatasetConfigSection
    )

    @model_validator(mode="before")
    def load_config(cls, values: dict[str, Any]):
        dataset_class = values.get("dataset_class")
        config_class = DatasetConfigRegistry.get(dataset_class)
        config_data = values.get("config", {})
        config_data["name"] = values.get("name")
        values["mode"] = DatasetMode(values.get("mode"))

        values["config"] = config_class.model_validate(config_data)
        return values


# Inference template defaults: the first selected templates, released on or before
# the cutoff, with the parsed template chains cached across seeds
_INFER_TEMPLATE = InferenceTemplateSettings(
    max_release_date=_CUTOFF_2021,
    cache=TemplateCacheSettings(template_chain_cache_max_bytes=512 * 2**20),
)


class _InferenceTemplateChecks(BaseModel):
    """A template setting that cannot apply at inference."""

    @field_validator("template", check_fields=False)
    @classmethod
    def _validate_inference_template_settings(
        cls, template: TemplateSettings
    ) -> TemplateSettings:
        if template.min_release_date_diff_days is not None:
            raise ValueError(
                "template.min_release_date_diff_days needs a query release date, "
                "which inference queries do not have. Use template.max_release_date."
            )
        return template


class InferenceDatasetConfigKwargs(_InferenceTemplateChecks):
    """Class to hold msa, template, and pocket sampling kwargs for inference pipeline"""

    ccd_file_path: CCDPathOrNone = None
    msa: InferenceMSASettings = InferenceMSASettings()
    template: InferenceTemplateSettings = _INFER_TEMPLATE
    pocket_sampling: PocketSamplingSettings = PocketSamplingSettings()


class InferenceJobConfig(_InferenceTemplateChecks):
    """Configuration section for Inference Datasets"""

    query_set: InferenceQuerySet
    seeds: list[int] = [42]
    ccd_file_path: CCDPathOrNone = None
    msa: MSASettings = MSASettings()
    template: TemplateSettings = _INFER_TEMPLATE
    template_preprocessor_settings: TemplatePreprocessorSettings
    pocket_sampling: PocketSamplingSettings = PocketSamplingSettings()
    # Whether template features are computed; without templates, chains get empty
    # template features whatever template inputs they name
    use_templates: bool = True


class InferenceDatasetSpec(DatasetSpec):
    """Full specification for inference dataset to be passed into DataModule"""

    name: str = "inference"
    dataset_class: str = "InferenceDataset"
    mode: DatasetMode = DatasetMode.prediction
    weight: float | None = None
    config: InferenceJobConfig
