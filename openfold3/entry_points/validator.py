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

import logging
import os
import platform
import random
import warnings
from datetime import timedelta
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal, Self

from lightning_fabric.plugins.collectives.torch_collective import default_pg_timeout
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic import ConfigDict as PydanticConfigDict

from openfold3.core.data.pipelines.preprocessing.template import (
    TemplatePreprocessorSettings,
)
from openfold3.core.data.tools.colabfold_msa_server import MsaComputationSettings
from openfold3.entry_points.parameters import (
    DEFAULT_CACHE_PATH,
    DEFAULT_CHECKPOINT_NAME,
    OPENFOLD_MODEL_CHECKPOINT_REGISTRY,
    get_default_checkpoint_dir,
)
from openfold3.projects.of3_all_atom.config.dataset_configs import (
    InferenceDatasetConfigKwargs,
    TrainingDatasetPaths,
)
from openfold3.projects.of3_all_atom.project_entry import (
    InferenceModelUpdate,
    ModelUpdate,
    TrainingModelUpdate,
)

logger = logging.getLogger(__name__)

ValidModeType = Literal["train", "predict", "eval", "test"]
ValidFp32MatmulPrecisionType = Literal["highest", "high", "medium"]


class CheckpointConfig(BaseModel):
    """Settings for training checkpoint writing."""

    monitor: str | None = None
    mode: str | None = "min"
    every_n_epochs: int = 1
    auto_insert_metric_name: bool = False
    filename: str | None = None
    enable_version_counter: bool = True
    save_last: bool = True
    save_top_k: int = -1
    every_n_train_steps: int | None = None
    save_on_train_epoch_end: bool | None = None
    train_time_interval: Any | None = None

    @model_validator(mode="after")
    def validate_checkpoint_settings(self):
        if self.every_n_train_steps not in (None, 0):
            raise ValueError(
                "Mid-epoch checkpointing is not allowed: set "
                "checkpoint_config.every_n_train_steps to null. "
                "Use every_n_epochs in the checkpoint callback "
                "config for epoch-boundary checkpointing."
            )
        if self.train_time_interval not in (None, 0, "", False):
            raise ValueError(
                "Mid-epoch checkpointing is not allowed: set "
                "checkpoint_config.train_time_interval to null. "
                "Use every_n_epochs in the checkpoint callback "
                "config for epoch-boundary checkpointing."
            )
        return self


class WandbConfig(BaseModel):
    """Configuration for Weights and Biases experiment result logging."""

    project: str | None = None
    experiment_name: str | None = None
    entity: str | None = None
    group: str | None = None
    id: str | None = None
    offline: bool = False


class LoggingConfig(BaseModel):
    """Settings for training logging."""

    log_lr: bool = True
    log_grads: bool = False
    log_level: Literal["debug", "info", "warning", "error"] | None = None
    wandb_config: WandbConfig | None = None


class DataModuleArgs(BaseModel):
    """Settings for openfold3.core.data.framework.data_module"""

    model_config = PydanticConfigDict(extra="forbid")
    batch_size: int = 1
    data_seed: int | None = None
    num_workers: int = 10
    prefetch_factor: int | None = None
    num_workers_validation: int = 4
    prefetch_factor_validation: int | None = None
    multiprocessing_context: str | None = "openfold-default"
    persistent_workers: bool = False
    epoch_len: int = 4


class ClusterEnvironmentOption(StrEnum):
    """How distributed ranks are launched and discovered.

    - ``auto`` (default): SLURM manages the ranks only if the process was
      launched by ``srun``; otherwise Lightning starts them locally. Same for
      single- and multi-GPU runs.
    - ``local``: Lightning always starts the ranks, ignoring any scheduler.
    - ``slurm``: SLURM always manages the ranks; launch with
      ``srun --ntasks-per-node=<devices>``.
    - ``mpi``: MPI manages the ranks (requires ``mpi4py``).
    """

    AUTO = "auto"
    SLURM = "slurm"
    LOCAL = "local"
    MPI = "mpi"


# pl.Trainer arguments that ExperimentRunner.trainer always sets itself
RUNNER_MANAGED_TRAINER_ARGS = frozenset(
    {"default_root_dir", "strategy", "callbacks", "logger"}
)


class PlTrainerArgs(BaseModel):
    """Arguments to configure pl.Trainer, including settings for number of devices.

    Only arguments that OpenFold3 reads or rewrites, or whose default differs
    from pl.Trainer's, are declared here. Any other pl.Trainer argument is
    passed through to pl.Trainer unchanged.
    """

    model_config = PydanticConfigDict(extra="allow")
    # pl.Trainer defaults to 1000 only if max_steps and max_time are unset
    max_epochs: int = 1000
    accelerator: str = "gpu"
    precision: int | str = "32-true"
    num_nodes: int = 1
    # Devices per node. pl.Trainer also accepts "auto", -1, device id lists and
    # strings such as "0,1", but the runner needs the device count for
    # world_size and the strategy. Supporting these additional options would
    # mean resolving it the same way as Lightning's private methods or removing
    # the OF3 custom calculation.
    devices: int = 1
    log_every_n_steps: int = 1
    enable_model_summary: bool = False
    enable_progress_bar: bool = True
    enable_checkpointing: bool = True
    accumulate_grad_batches: int = 1
    gradient_clip_val: int | float | None = None
    gradient_clip_algorithm: str | None = None
    use_distributed_sampler: bool = True

    # Extra arguments that are not passed directly to pl.Trainer
    deepspeed_config_path: Path | None = None
    distributed_timeout: timedelta | None = default_pg_timeout
    mpi_plugin: bool = False
    # See ClusterEnvironmentOption; overridable with --cluster-environment.
    cluster_environment: ClusterEnvironmentOption = ClusterEnvironmentOption.AUTO

    @field_validator("devices")
    @classmethod
    def check_devices_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError(
                "pl_trainer_args.devices must be a positive number of devices per node."
            )
        return value

    @model_validator(mode="after")
    def reject_runner_managed_args(self) -> Self:
        managed = sorted(RUNNER_MANAGED_TRAINER_ARGS & set(self.model_extra or {}))
        if managed:
            raise ValueError(
                f"pl_trainer_args {managed} cannot be set: OpenFold3 sets these "
                f"pl.Trainer arguments itself."
            )
        return self


class OutputWritingSettings(BaseModel):
    """File formats to use for writing inference prediction results.

    Used by OF3OutputWriter in openfold3.core.runners.writer
    """

    structure_format: Literal["pdb", "cif", "cif.gz"] = "cif"
    full_confidence_output_format: Literal["json", "npz"] = "json"
    full_confidence_output_dtype: Literal["float16", "float32"] = "float16"
    write_features: bool = False
    write_latent_outputs: bool = False
    write_full_confidence_scores: bool = True


class ExperimentSettings(BaseModel):
    """General settings for all experiments"""

    mode: ValidModeType
    output_dir: Path = Path("./")
    log_dir: Path | None = None
    # torch.set_float32_matmul_precision including for custom Triton kernels.
    fp32_matmul_precision: ValidFp32MatmulPrecisionType = "highest"

    @field_validator("output_dir", mode="after")
    def create_output_dir(cls, value: Path):
        if not value.exists():
            value.mkdir(parents=True, exist_ok=True)
        return value


class CheckpointLoadingSettings(BaseModel):
    """
    Provides more granular control over checkpoint loading.
    While the standard PL process restores the entire training state,
    these settings allow for selective loading of specific components.
    """

    manual_checkpoint_loading: bool = False
    init_from_ema_weights: bool = False
    restore_lr_scheduler: bool = False
    restore_time_step: bool = False
    strict_loading: bool = True


class ProfilerConfig(BaseModel):
    """
    Configuration for PyTorch profiler with Chrome trace output.
    When enabled, wraps training with torch.profiler and writes Chrome trace
    files that can be viewed in chrome://tracing or Perfetto.
    """

    enabled: bool = False
    dirpath: str = "logs/profiler_traces"
    filename: str = "profile_trace"
    skip_first: int = 0
    wait: int = 1
    warmup: int = 1
    active: int = 3
    repeat: int = 0
    record_shapes: bool = True
    profile_memory: bool = False
    with_stack: bool = True


class MemorySnapshotConfig(BaseModel):
    """
    Configuration for memory snapshot profiling.
    When enabled, records GPU memory allocation history and dumps a pickle
    file that can be visualized at https://pytorch.org/memory_viz
    """

    enabled: bool = False
    output_path: str = "memory_snapshot.pickle"
    # Step to record a snapshot. Set to null to disable step-based snapshotting.
    start_step: int | None = 0
    dump_on_oom: bool = False
    stacks: str | None = None

    @model_validator(mode="after")
    def default_stacks_for_platform(self):
        if self.stacks is None:
            # "all" (C++ + Python) requires libunwind which is x86_64 only
            self.stacks = "all" if platform.machine() == "x86_64" else "python"
        return self


class TrainingExperimentSettings(ExperimentSettings):
    """General settings specific for training experiments"""

    mode: ValidModeType = "train"
    seed: int = 42
    restart_checkpoint_path: str | None = None
    preemption_safe_resume: bool = False
    ckpt_load_settings: CheckpointLoadingSettings = CheckpointLoadingSettings()

    @field_validator("restart_checkpoint_path", mode="before")
    def validate_checkpoint_path(cls, value: Any) -> str | None:
        """
        Validates the restart_checkpoint_path.

        The path can be one of the following:
        - None (if no checkpoint is provided).
        - A special string: "last", "hpc", "registry" accepted by PL.
        - A string representing a valid path to a file.
        - A string representing a valid path to a directory (for deepspeed checkpoints).
        """
        # PL accepted strings
        allowed_strings = ["last", "hpc", "registry"]
        allowed_values = allowed_strings + [None]

        if value not in allowed_values and not Path(value).exists():
            raise ValueError(
                f'"{value}" is not a valid file, directory, or accepted keyword '
                f"({', '.join(allowed_strings)})"
            )
        return value

    @model_validator(mode="after")
    def validate_ckpt_load_settings(self):
        manual_settings_enabled = any(
            [
                self.ckpt_load_settings.init_from_ema_weights,
                self.ckpt_load_settings.restore_lr_scheduler,
                self.ckpt_load_settings.restore_time_step,
            ]
        )
        if (
            not self.ckpt_load_settings.manual_checkpoint_loading
            and manual_settings_enabled
        ):
            raise ValueError(
                "If any manual checkpoint loading settings are enabled, "
                "manual_checkpoint_loading must be set to True."
            )
        if (
            self.restart_checkpoint_path is None
            and self.ckpt_load_settings.manual_checkpoint_loading
        ):
            raise ValueError(
                "If manual_checkpoint_loading is set to True, "
                "restart_checkpoint_path must be provided."
            )

        return self


def generate_seeds(start_seed, num_seeds):
    """Helper function for generating random seeds."""
    random.seed(start_seed)
    return [random.randint(0, 2**32 - 1) for _ in range(num_seeds)]


class InferenceExperimentSettings(ExperimentSettings):
    """General settings specific for inference experiments"""

    mode: ValidModeType = "predict"
    fp32_matmul_precision: ValidFp32MatmulPrecisionType = "high"
    seeds: list[int] = [42]
    use_msa_server: bool = True
    use_templates: bool = True
    skip_existing: bool = False

    @model_validator(mode="before")
    @classmethod
    def generate_seeds(cls, data: Any) -> Any:
        """Expand `seeds: <int>` with `num_seeds: N` into N generated seeds.

        The seeds are given either as a starting seed plus `num_seeds`, or as a
        list without `num_seeds`. Only the resulting list is kept.
        """
        if not isinstance(data, dict):
            return data
        data = dict(data)
        num_seeds = data.pop("num_seeds", None)
        seeds = data.get("seeds")

        if num_seeds is None:
            # Pydantic would already catch this, but we want to give a more
            # helpful error message.
            if isinstance(seeds, int):
                raise ValueError(
                    f"seeds is a single starting seed ({seeds}) but num_seeds isn't"
                    " set. Set num_seeds to generate seeds from it, or give a list"
                    " of seeds."
                )
            return data
        if not isinstance(seeds, int):
            raise ValueError(
                f"num_seeds ({num_seeds}) needs seeds to be a single starting seed,"
                f" got {seeds!r}"
            )
        data["seeds"] = generate_seeds(seeds, num_seeds)
        return data


class ExperimentConfig(BaseModel):
    """Base set of arguments expected for all experiments"""

    experiment_settings: ExperimentSettings
    pl_trainer_args: PlTrainerArgs = PlTrainerArgs()
    model_update: ModelUpdate
    user_default_runner_yaml_path: Path | None = None
    memory_snapshot: MemorySnapshotConfig = MemorySnapshotConfig()
    profiler: ProfilerConfig = ProfilerConfig()

    @model_validator(mode="after")
    def check_single_profiler(self) -> Self:
        trainer_extra = self.pl_trainer_args.model_extra or {}
        if self.profiler.enabled and trainer_extra.get("profiler") is not None:
            raise ValueError(
                "Set either profiler.enabled or pl_trainer_args.profiler, not both."
            )
        return self


class TrainingExperimentConfig(ExperimentConfig):
    """Training experiment config"""

    # pydantic model setting to prevent extra fields in main experiment config
    model_config = PydanticConfigDict(extra="forbid")
    # required arguments for training experiment
    dataset_paths: dict[str, TrainingDatasetPaths]
    dataset_configs: dict[str, Any]

    experiment_settings: TrainingExperimentSettings = TrainingExperimentSettings()
    logging_config: LoggingConfig = LoggingConfig()
    checkpoint_config: CheckpointConfig = CheckpointConfig()
    model_update: TrainingModelUpdate = TrainingModelUpdate()
    data_module_args: DataModuleArgs = DataModuleArgs()

    @model_validator(mode="after")
    def synchronize_seeds(self):
        """
        Ensures data_seed in DataModuleArgs is set. If it isn't, it will
        default to the model seed.
        """
        model_seed = self.experiment_settings.seed
        data_seed = self.data_module_args.data_seed
        world_size = self.pl_trainer_args.devices * self.pl_trainer_args.num_nodes

        # TODO: Currently this will never be true because 42 is the default seed.
        #  Revisit after removing the default seed value for training and inference
        if model_seed is None and world_size > 1:
            raise ValueError("For distributed training, seed must be specified")

        if data_seed is None:
            self.data_module_args.data_seed = model_seed

        return self

    @model_validator(mode="after")
    def check_distributed_sampler(self) -> Self:
        """Training always uses OF3DistributedSampler, so turning off the
        distributed sampler would only apply to validation."""
        if not self.pl_trainer_args.use_distributed_sampler:
            raise ValueError(
                "pl_trainer_args.use_distributed_sampler: false is not supported "
                "for training."
            )
        return self

    @model_validator(mode="after")
    def check_resume_needs_checkpointing(self) -> Self:
        """Lightning only finds the "last" checkpoint through its checkpoint
        callbacks, which are disabled with checkpointing. Without them it warns
        and starts from scratch."""
        if self.pl_trainer_args.enable_checkpointing:
            return self
        settings = self.experiment_settings
        if settings.preemption_safe_resume:
            raise ValueError(
                "experiment_settings.preemption_safe_resume requires "
                "pl_trainer_args.enable_checkpointing to be true."
            )
        if settings.restart_checkpoint_path == "last":
            raise ValueError(
                'experiment_settings.restart_checkpoint_path: "last" requires '
                "pl_trainer_args.enable_checkpointing to be true; to resume "
                "without saving new checkpoints, set restart_checkpoint_path to "
                "an explicit checkpoint file."
            )
        return self

    @model_validator(mode="after")
    def check_preemption_safe(self):
        """
        Checks whether preemption_safe_resume settings are valid.
        Currently, this only supports jobs that use wandb logging
        with a set id.

        It will have the following effects if set:
        1. When restarted, the run will resume from the last locally
           saved checkpoint for a given wandb id.
        2. ckpt_load_settings will be disabled if the run
           already exists and has existing checkpoints.
        3. restart_checkpoint_path will be set to "last" if the run
           already exists and has existing checkpoints.
        """
        if not self.experiment_settings.preemption_safe_resume:
            return self

        wandb_config = self.logging_config.wandb_config
        if wandb_config is None:
            raise ValueError(
                "The `preemption_safe_resume` setting currently only supports jobs "
                "run with wandb. Please provide a wandb_config."
            )
        if wandb_config.id is None:
            raise ValueError(
                "The `preemption_safe_resume` setting requires wandb_config.id to "
                "be set. This ensures that if a job is preempted, the new job resumes "
                "from the same id."
            )

        return self


class InferenceExperimentConfig(ExperimentConfig):
    """Inference experiment config"""

    # pydantic model setting to prevent extra fields in main experiment config
    model_config = PydanticConfigDict(extra="forbid")
    inference_ckpt_path: Path | None = None
    inference_ckpt_name: str | None = None

    # default location to look for parameters if no ckpt_path is given
    cache_path: Path | None = None

    experiment_settings: InferenceExperimentSettings = InferenceExperimentSettings()
    model_update: InferenceModelUpdate = InferenceModelUpdate()
    data_module_args: DataModuleArgs = DataModuleArgs()
    dataset_config_kwargs: InferenceDatasetConfigKwargs = InferenceDatasetConfigKwargs()
    output_writer_settings: OutputWritingSettings = OutputWritingSettings()
    msa_computation_settings: MsaComputationSettings = Field(
        default_factory=MsaComputationSettings
    )
    template_preprocessor_settings: TemplatePreprocessorSettings = Field(
        default_factory=lambda: TemplatePreprocessorSettings(mode="predict")
    )

    @model_validator(mode="before")
    @classmethod
    def set_default_cache_path(cls, data):
        """Set default cache_path if not provided"""
        if data.get("cache_path") is None:
            cache_path = os.environ.get("OPENFOLD_CACHE") or DEFAULT_CACHE_PATH
            Path(cache_path).mkdir(parents=True, exist_ok=True)
            data["cache_path"] = cache_path
        return data

    @model_validator(mode="before")
    @classmethod
    def check_single_ckpt_selection(cls, data: Any) -> Any:
        """Reject giving both a checkpoint path and a checkpoint name.

        This checks the input: when only a name (or neither) is given,
        `validate_ckpt_settings` and `_try_default_ckpt_path` fill in both.
        """
        if (
            isinstance(data, dict)
            and data.get("inference_ckpt_path") is not None
            and data.get("inference_ckpt_name") is not None
        ):
            raise ValueError(
                "Set either inference_ckpt_path or inference_ckpt_name, not both."
            )
        return data

    @model_validator(mode="after")
    def validate_ckpt_settings(self):
        """Validates inference_ckpt_path and inference_ckpt name settings."""
        # Prioritize using checkpoint path when set
        if isinstance(self.inference_ckpt_path, Path):
            if self.inference_ckpt_path.exists():
                return self
            raise ValueError(
                f"Provided checkpoint path {self.inference_ckpt_path} does not exist"
            )

        elif self.inference_ckpt_name is not None:
            # validate checkpoint name is in registry
            if self.inference_ckpt_name not in OPENFOLD_MODEL_CHECKPOINT_REGISTRY:
                raise ValueError(
                    f"inference_ckpt_name {self.inference_ckpt_name} not found in "
                    "checkpoint registry. Please select from "
                    f"{list(OPENFOLD_MODEL_CHECKPOINT_REGISTRY.keys())}."
                )

            # validate checkpoint name is compatible with current version
            current_openfold3_version = Version(version("openfold3"))
            allowed_versions = SpecifierSet(
                OPENFOLD_MODEL_CHECKPOINT_REGISTRY[
                    self.inference_ckpt_name
                ].version_compatibility
            )
            # Use prereleases=True so that dev versions (e.g. 0.4.1.dev0
            # from setuptools_scm) are not excluded by the specifier check.
            if not allowed_versions.contains(
                current_openfold3_version, prereleases=True
            ):
                raise ValueError(
                    f"Selected checkpoint {self.inference_ckpt_name} is not compatible "
                    "with the currently installed OpenFold3 version "
                    f"{current_openfold3_version}. Allowed versions for this "
                    f"checkpoint are {allowed_versions}."
                )
        else:
            logger.info(
                "No inference_ckpt_path or inference_ckpt_name provided, "
                "selecting default checkpoint."
            )
            self.inference_ckpt_name = DEFAULT_CHECKPOINT_NAME
        return self

    @model_validator(mode="after")
    def _try_default_ckpt_path(self):
        """Attempt to use and/or download default checkpoint.

        This function will:
        1) Attempt to find the checkpoints in the path specified by
           `cache_path` / `CHECKPOINT_ROOT_FILENAME`,
        2) If not found, raises an error
        3) Set the inference_ckpt_path to the found or downloaded checkpoint path.
        """
        # Skip ckpt selection if ckpt is previously specified
        if self.inference_ckpt_path is not None:
            return self

        param_dir = get_default_checkpoint_dir(cache_path=self.cache_path)
        path_to_ckpt = (
            param_dir
            / OPENFOLD_MODEL_CHECKPOINT_REGISTRY[self.inference_ckpt_name].file_name
        )

        if not path_to_ckpt.exists():
            raise ValueError(
                f"Default checkpoint {self.inference_ckpt_name} not found"
                f" in {param_dir}, cowardly refusing to perform inference."
                "Please run `setup_openfold` to download the current default parameters"
                " or specify a valid checkpoint path with `--inference-ckpt-path`"
            )

        self.inference_ckpt_path = path_to_ckpt

        return self

    @model_validator(mode="after")
    def synchronize_seeds(self):
        """
        Ensures data_seed in DataModuleArgs is set. If it isn't, it will
        default to the first model seed in the provided list.
        """
        model_seeds = self.experiment_settings.seeds
        data_seed = self.data_module_args.data_seed

        if data_seed is None:
            self.data_module_args.data_seed = model_seeds[0]

        return self

    @model_validator(mode="after")
    def copy_ccd_file_path(self):
        """Copies ccd_file_path dataset_config_kwargs>template_preprocessor_settings."""
        if self.dataset_config_kwargs.ccd_file_path is not None:
            if self.template_preprocessor_settings.ccd_file_path is not None:
                warnings.warn(
                    "Overwriting ccd_file_path in template_preprocessor_settings with "
                    "dataset_config_kwargs.ccd_file_path. We recommend specifying "
                    "ccd_file_path only in dataset_config_kwargs.",
                    stacklevel=2,
                )
            self.template_preprocessor_settings.ccd_file_path = (
                self.dataset_config_kwargs.ccd_file_path
            )

        return self


class AlignMsaServerConfig(BaseModel):
    """Settings for the ``align-msa-server`` command."""

    model_config = PydanticConfigDict(extra="forbid")
    msa_computation_settings: MsaComputationSettings = Field(
        default_factory=MsaComputationSettings
    )
    template_preprocessor_settings: TemplatePreprocessorSettings = Field(
        default_factory=lambda: TemplatePreprocessorSettings(mode="predict")
    )

    @classmethod
    def from_config_dict(
        cls,
        raw_config: dict[str, Any] | None,
        output_dir: Path,
        *,
        use_templates: bool = True,
    ) -> Self:
        """Build settings from a structured or legacy flat MSA YAML dict."""
        data = dict(raw_config or {})
        section_keys = {"msa_computation_settings", "template_preprocessor_settings"}
        if data and not any(key in data for key in section_keys):
            data = {"msa_computation_settings": data}

        msa_dict = dict(data.get("msa_computation_settings") or {})
        configured_output = msa_dict.get("msa_output_directory")
        if configured_output is not None and Path(configured_output) != output_dir:
            raise ValueError(
                f"Output directory mismatch: CLI argument '{output_dir}' "
                f"vs settings file '{configured_output}'. Please ensure they match "
                "or omit 'msa_output_directory' from your settings file."
            )
        msa_dict["msa_output_directory"] = output_dir
        data["msa_computation_settings"] = msa_dict

        if use_templates:
            template_dict = dict(data.get("template_preprocessor_settings") or {})
            if template_dict.get("mode", "predict") != "predict":
                raise ValueError(
                    "align-msa-server only supports template preprocessing "
                    "with mode='predict'."
                )
            if template_dict.get("output_directory") is None:
                template_dict["output_directory"] = output_dir / "templates"
            data["template_preprocessor_settings"] = template_dict
        else:
            data.pop("template_preprocessor_settings", None)

        config = cls.model_validate(data)
        config.msa_computation_settings.save_openfold_outputs = True
        config.msa_computation_settings.set_saved_output_root(output_dir)
        return config
