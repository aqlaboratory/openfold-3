# Copyright 2026 AlQuraishi Laboratory
# Copyright 2026 Outpace Bio, Inc.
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

import contextlib
import json
import logging
import os
import shutil
import sys
from abc import ABC, abstractmethod
from functools import cached_property, wraps
from pathlib import Path
from typing import Any

import ml_collections as mlc
import pytorch_lightning as pl
import torch
import wandb
from lightning_fabric.plugins.environments.cluster_environment import (
    ClusterEnvironment,
)
from lightning_fabric.plugins.environments.lightning import LightningEnvironment
from lightning_fabric.plugins.environments.mpi import MPIEnvironment
from lightning_fabric.plugins.environments.slurm import SLURMEnvironment
from lightning_fabric.utilities.rank_zero import _get_rank
from pydantic import BaseModel
from pytorch_lightning.callbacks.lr_monitor import LearningRateMonitor
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.profilers import PyTorchProfiler
from pytorch_lightning.strategies import DDPStrategy, DeepSpeedStrategy

from openfold3.core.data.framework.data_module import (
    DataModule,
    DataModuleConfig,
    InferenceDataModule,
)
from openfold3.core.runners.writer import OF3OutputWriter
from openfold3.core.utils.callbacks import (
    LogInferenceQuerySet,
    MemorySnapshot,
    PredictTimer,
    RankSpecificSeedCallback,
    SecondsPerIterationProgressBar,
)
from openfold3.core.utils.checkpoint_loading_utils import (
    get_state_dict_from_checkpoint,
    load_checkpoint,
)
from openfold3.core.utils.precision_utils import OF3DeepSpeedPrecision
from openfold3.core.utils.script_utils import set_ulimits
from openfold3.core.utils.strategy_utils import Rank0BroadcastStrategy
from openfold3.entry_points.validator import (
    ClusterEnvironmentOption,
    ExperimentConfig,
    InferenceExperimentConfig,
    TrainingExperimentConfig,
    generate_seeds,
)
from openfold3.projects.of3_all_atom import safe_globals  # noqa: F401
from openfold3.projects.of3_all_atom.config.dataset_configs import (
    InferenceDatasetSpec,
    InferenceJobConfig,
    TrainingDatasetSpec,
)
from openfold3.projects.of3_all_atom.config.inference_query_format import (
    InferenceQuerySet,
)
from openfold3.projects.of3_all_atom.model import MODEL_VERSION as OF3_MODEL_VERSION
from openfold3.projects.of3_all_atom.project_entry import ModelUpdate, OF3ProjectEntry

logger = logging.getLogger(__name__)

INFERENCE_INTERMEDIATES_DIRNAME = "openfold3_intermediates"
MSA_INTERMEDIATE_DIRNAME = "colabfold_msas"
TEMPLATE_INTERMEDIATE_DIRNAME = "template_data"


def rank_zero_only(fn):
    """Decorator to ensure a function is only executed on rank zero."""

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        if self.is_rank_zero:
            return fn(self, *args, **kwargs)
        return None

    return wrapper


def _accelerator_will_use_mps(accelerator: str) -> bool:
    """Whether `accelerator` resolves to MPS at runtime.

    True for `"mps"`, and also for `"gpu"`/`"auto"` (PyTorch Lightning's
    defaults) whenever MPS is the available accelerator.
    """
    if accelerator not in ("mps", "gpu", "auto"):
        return False
    from pytorch_lightning.accelerators import MPSAccelerator

    return MPSAccelerator.is_available()


def _model_update_with_mps_preset(model_update: ModelUpdate) -> ModelUpdate:
    """Add the `mps` preset to `model_update` unless it's already present.

    `model_update.custom` still overrides any value from the preset, since
    presets are applied before `custom` (see
    `ProjectEntry.get_model_config_with_update`).
    """
    if "mps" in model_update.presets:
        return model_update
    return ModelUpdate(
        presets=[*model_update.presets, "mps"],
        custom=model_update.custom,
    )


class ExperimentRunner(ABC):
    """Abstract class for experiments"""

    def __init__(self, experiment_config: ExperimentConfig):
        self.experiment_config = experiment_config

        self.mode = experiment_config.experiment_settings.mode
        self.pl_trainer_args = experiment_config.pl_trainer_args
        self.deepspeed_config_path = self.pl_trainer_args.deepspeed_config_path

        # typical model update config
        self.model_update = experiment_config.model_update
        self.memory_snapshot = experiment_config.memory_snapshot
        self.profiler_config = experiment_config.profiler

    def setup(self) -> None:
        """Set up the experiment environment.

        This includes configuring logging, setting the random seed,
        and initializing WandB if enabled.
        """

        # Set resource limits
        set_ulimits()

        precision = self.experiment_config.experiment_settings.fp32_matmul_precision
        torch.set_float32_matmul_precision(precision)
        logger.info(f"Set fp32 matmul precision to {precision!r}")

    ###############
    # Model and dataset setup
    ###############
    @property
    def project_entry(self) -> OF3ProjectEntry:
        """Get the project entry from the registry."""
        return OF3ProjectEntry()

    @cached_property
    def model_config(self) -> mlc.ConfigDict:
        """Retrieve the model configuration."""
        model_update = self.model_update
        if _accelerator_will_use_mps(self.pl_trainer_args.accelerator):
            model_update = _model_update_with_mps_preset(model_update)
        return self.project_entry.get_model_config_with_update(model_update)

    @cached_property
    def lightning_module(self) -> pl.LightningModule:
        """Instantiate and return the model."""
        return self.project_entry.runner(self.model_config, log_dir=self.log_dir)

    @cached_property
    def output_dir(self) -> Path:
        """Get or create the output directory."""
        _out_dir = self.experiment_config.experiment_settings.output_dir
        _out_dir.mkdir(exist_ok=True, parents=True)
        return _out_dir

    @cached_property
    def log_dir(self) -> Path:
        """Get or create the log directory."""
        _log_dir = self.experiment_config.experiment_settings.log_dir
        if _log_dir is None:
            _log_dir = self.output_dir / "logs"
        _log_dir.mkdir(exist_ok=True, parents=True)
        return _log_dir

    @cached_property
    @abstractmethod
    def ckpt_path(self) -> str | None:
        """Get the checkpoint path for the model."""
        pass

    @property
    @abstractmethod
    def data_module_config(self) -> DataModuleConfig:
        """Construct arguments for the data_module."""
        pass

    @cached_property
    def lightning_data_module(self):
        return DataModule(self.data_module_config)

    ###############
    # Distributed properties
    ###############
    @cached_property
    def num_gpus(self) -> int:
        """Retrieves the number of nodes available for training."""
        return self.pl_trainer_args.devices

    @cached_property
    def num_nodes(self) -> int:
        """Retrieves the number of nodes available for training."""
        return self.pl_trainer_args.num_nodes

    @property
    def world_size(self) -> int:
        """Compute the world size based on GPUs and nodes."""
        return self.num_gpus * self.num_nodes

    @property
    def is_distributed(self) -> bool:
        """Check if the training is distributed using the world size."""
        return self.world_size > 1

    @property
    def is_mpi(self) -> bool:
        """Check if MPI plugin is enabled."""
        return self.pl_trainer_args.mpi_plugin

    @property
    def is_rank_zero(self) -> bool:
        """Check if the current process is rank zero in an MPI environment."""
        if self.is_mpi:
            env = self.cluster_environment
            assert env is not None  # is_mpi always resolves to MPIEnvironment
            return env.global_rank() == 0
        else:
            _rank = _get_rank()
            return (_rank is None) or (_rank == 0)

    @property
    def cluster_environment(self) -> ClusterEnvironment | None:
        """Cluster environment passed to Lightning.

        Default (``auto``): SLURM manages the ranks only if this process was
        launched by ``srun``; otherwise Lightning starts the ranks locally.
        This holds for single- and multi-GPU runs alike. Returns
        ``LightningEnvironment`` inside a SLURM allocation without srun, and
        ``None`` (Lightning detects the environment) everywhere else.

        To change it, set ``pl_trainer_args.cluster_environment`` in the
        runner yaml or pass ``run_openfold predict --cluster-environment``:
        ``local`` -> ``LightningEnvironment``, ``slurm`` ->
        ``SLURMEnvironment``, ``mpi`` -> ``MPIEnvironment`` (also selected by
        the legacy ``mpi_plugin`` flag).

        Lightning's own detection adopts ``SLURMEnvironment`` for any process
        inside a SLURM allocation, including ``sbatch`` without ``srun``, where
        no sibling ranks are ever launched and distributed init blocks forever
        (issue #47). ``SLURM_STEP_ID`` is only set for srun-launched steps, so
        its absence identifies that case.
        """
        choice = self.pl_trainer_args.cluster_environment
        if self.is_mpi:
            # Legacy flag, equivalent to cluster_environment="mpi".
            choice = ClusterEnvironmentOption.MPI

        explicit_environments: dict[
            ClusterEnvironmentOption, type[ClusterEnvironment]
        ] = {
            ClusterEnvironmentOption.SLURM: SLURMEnvironment,
            ClusterEnvironmentOption.LOCAL: LightningEnvironment,
            ClusterEnvironmentOption.MPI: MPIEnvironment,
        }
        if choice in explicit_environments:
            return explicit_environments[choice]()

        # ClusterEnvironmentOption.AUTO
        if SLURMEnvironment.detect() and "SLURM_STEP_ID" not in os.environ:
            logger.warning(
                "Inside a SLURM allocation but not launched by srun: using the"
                " local launcher instead of SLURM rank binding. Set"
                " pl_trainer_args.cluster_environment to 'slurm' or 'local' to"
                " silence this warning, and launch with"
                " `srun --ntasks-per-node=<devices>` if SLURM should manage"
                " the ranks."
            )
            return LightningEnvironment()
        return None

    @cached_property
    def strategy(self) -> DDPStrategy | DeepSpeedStrategy | str:
        """Determine and return the training strategy."""
        if self.deepspeed_config_path is not None:
            _strategy = DeepSpeedStrategy(
                config=self.deepspeed_config_path,
                cluster_environment=self.cluster_environment,
                precision_plugin=OF3DeepSpeedPrecision(
                    precision=self.pl_trainer_args.precision
                ),
                timeout=self.pl_trainer_args.distributed_timeout,
            )
            _strategy.config["zero_force_ds_cpu_optimizer"] = False

            return _strategy

        if self.is_distributed:
            return Rank0BroadcastStrategy(
                cluster_environment=self.cluster_environment,
                timeout=self.pl_trainer_args.distributed_timeout,
            )

        return "auto"

    ###############
    # Logging and Callbacks
    ###############

    @cached_property
    def callbacks(self):
        """Set up and return the list of callbacks."""
        _callbacks: list[pl.Callback] = []
        if self.pl_trainer_args.enable_progress_bar:
            _callbacks.append(SecondsPerIterationProgressBar())

        if self.memory_snapshot.enabled:
            _callbacks.append(
                MemorySnapshot(
                    output_path=self.memory_snapshot.output_path,
                    start_step=self.memory_snapshot.start_step,
                    dump_on_oom=self.memory_snapshot.dump_on_oom,
                    stacks=self.memory_snapshot.stacks,
                )
            )

        return _callbacks

    @cached_property
    def loggers(self):
        """Retrieve the list of loggers to be used in the experiment."""
        _loggers = []
        return _loggers

    ###############
    # pl.Trainer class and run command
    ###############

    def _build_profiler(self) -> PyTorchProfiler:
        """Build a PyTorch profiler from the profiler config."""
        cfg = self.profiler_config
        return PyTorchProfiler(
            dirpath=cfg.dirpath,
            filename=cfg.filename,
            schedule=torch.profiler.schedule(
                skip_first=cfg.skip_first,
                wait=cfg.wait,
                warmup=cfg.warmup,
                active=cfg.active,
                repeat=cfg.repeat,
            ),
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=cfg.record_shapes,
            profile_memory=cfg.profile_memory,
            with_stack=cfg.with_stack,
            on_trace_ready=torch.profiler.tensorboard_trace_handler(cfg.dirpath),
        )

    @cached_property
    def trainer(self) -> pl.Trainer:
        """Create and return the trainer instance."""
        trainer_args = self.pl_trainer_args.model_dump(
            exclude={
                "deepspeed_config_path",
                "distributed_timeout",
                "mpi_plugin",
                "cluster_environment",
            }
        )
        trainer_args.update(
            {
                "default_root_dir": self.output_dir,
                "strategy": self.strategy,
                "callbacks": self.callbacks,
                "logger": self.loggers,
            }
        )

        if self.profiler_config.enabled:
            trainer_args["profiler"] = self._build_profiler()

        # DDP/DeepSpeed strategies carry the cluster environment themselves; the
        # plain "auto" strategy does not, so pass it as a plugin to make the
        # resolution identical for single- and multi-GPU runs.
        cluster_environment = self.cluster_environment
        if isinstance(self.strategy, str) and cluster_environment is not None:
            trainer_args["plugins"] = [cluster_environment]

        return pl.Trainer(**trainer_args)

    def run(self) -> Any:
        """Run the experiment in the specified mode.

        Depending on the mode (train, eval, test, predict), the corresponding
        PyTorch Lightning method is invoked.
        """
        # Run process appropriate process
        logger.info(f"Running {self.mode} mode.")
        # Training + validation
        if self.mode == "train":
            target_method = self.trainer.fit
        elif self.mode == "profile":
            raise NotImplementedError("Profiling mode not yet implemented.")
        elif self.mode == "eval":
            target_method = self.trainer.validate
        elif self.mode == "test":
            target_method = self.trainer.test
        elif self.mode == "predict":
            raise NotImplementedError(
                "To be implemented by `InferenceExperimentRunner`"
            )
        else:
            raise ValueError(
                f"""Invalid mode argument: {self.mode}. Choose one of "
                "'train', 'test', 'predict', 'eval'."""
            )

        return target_method(
            model=self.lightning_module,
            datamodule=self.lightning_data_module,
            ckpt_path=self.ckpt_path,
        )


class TrainingExperimentRunner(ExperimentRunner):
    """Training experiment builder."""

    def __init__(self, experiment_config: TrainingExperimentConfig):
        super().__init__(experiment_config)

        self.seed = experiment_config.experiment_settings.seed
        self.restart_checkpoint_path = (
            experiment_config.experiment_settings.restart_checkpoint_path
        )
        self.preemption_safe_resume = (
            experiment_config.experiment_settings.preemption_safe_resume
        )
        self.ckpt_load_settings = (
            experiment_config.experiment_settings.ckpt_load_settings
        )
        self.dataset_paths = experiment_config.dataset_paths
        self.dataset_configs = experiment_config.dataset_configs
        self.data_module_args = experiment_config.data_module_args
        self.logging_config = experiment_config.logging_config
        self.checkpoint_config = experiment_config.checkpoint_config

        self.update_trainer_config()

    def setup(self) -> None:
        """Set up the experiment environment.

        This includes configuring logging, setting the random seed,
        and initializing WandB if enabled.
        """
        super().setup()
        self._setup_logger()
        if self.use_wandb:
            self._wandb_setup()

        if self.do_manual_ckpt_loading:
            self.manual_load_checkpoint()

    def _set_trainer_gradient_clipping(
        self, clip_val: float | None, algorithm: str | None
    ) -> None:
        """Set pl_trainer_args gradient clipping, erroring on conflicting settings."""
        gradient_clip_val = self.pl_trainer_args.gradient_clip_val
        gradient_clip_algorithm = self.pl_trainer_args.gradient_clip_algorithm
        val_conflicts = gradient_clip_val not in (None, clip_val)
        algorithm_conflicts = gradient_clip_algorithm not in (None, algorithm)
        if val_conflicts or algorithm_conflicts:
            raise ValueError(
                f"pl_trainer_args ({gradient_clip_val=}, {gradient_clip_algorithm=}) "
                f"conflicts with the settings implied by the model config's "
                f"settings.gradient_clipping ({clip_val=}, {algorithm=}). Configure "
                f"gradient clipping with "
                f"model_update.custom.settings.gradient_clipping instead."
            )
        self.pl_trainer_args.gradient_clip_val = clip_val
        self.pl_trainer_args.gradient_clip_algorithm = algorithm

    def update_trainer_config(self):
        """
        Update trainer configuration based on model settings.
        This handles gradient clipping and accumulation settings.
        """
        if self.model_config.settings.gradient_clipping.per_sample_clipping:
            self._set_trainer_gradient_clipping(None, None)

            # The training step with per-sample gradient clipping handles this
            # internally PL does not support manual optimization with
            # accumulate_grad_batches
            if self.pl_trainer_args.accumulate_grad_batches > 1:
                # If set in trainer args, move to model config and set to 1 in trainer
                pl_accum_grad_batches = self.pl_trainer_args.accumulate_grad_batches
                self.model_config.update(
                    {
                        "settings": {
                            "manual_optimization": {
                                "accumulate_grad_batches": pl_accum_grad_batches
                            }
                        }
                    }
                )
                self.pl_trainer_args.accumulate_grad_batches = 1

            # Disable the `LearningRateMonitor` callback, logging is handled
            # manually in the training step
            if self.logging_config.log_lr and self.use_wandb:
                self.model_config.update(
                    {"settings": {"manual_optimization": {"log_lr": True}}}
                )
                self.logging_config.log_lr = False

        else:
            # If not doing per-sample grad clipping, set the clipping value in
            # the trainer args to be handled by PL
            clip_val = self.model_config.settings.gradient_clipping.clip_val

            # If DeepSpeed is enabled, these values will be passed to the DS config
            self._set_trainer_gradient_clipping(clip_val, "norm")

        # Update distributed sync seed used in the model
        # Currently used to sync the number of recycles across ranks
        self.model_config.update({"architecture": {"shared": {"sync_seed": self.seed}}})

    @cached_property
    def data_module_config(self) -> DataModuleConfig:
        """Make a DataModuleConfig from self.dataset_paths and self.dataset_configs."""
        cfgs = []
        for mode, ds_specs in self.dataset_configs.items():
            for name, spec in ds_specs.items():
                spec["name"] = name
                spec["mode"] = mode
                spec["config"]["dataset_paths"] = self.dataset_paths[name]

                cfgs.append(TrainingDatasetSpec.model_validate(spec))

        return DataModuleConfig(datasets=cfgs, **self.data_module_args.model_dump())

    @property
    def resume_existing_run(self):
        # Preemption-safe resume option is currently only valid if wandb is enabled.
        return self.preemption_safe_resume and self.use_wandb and self.wandb.run_exists

    @property
    def do_manual_ckpt_loading(self) -> bool:
        # If resuming from existing wandb run, do not manually load checkpoint
        if self.resume_existing_run:
            return False
        do_manual = self.ckpt_load_settings.manual_checkpoint_loading
        logger.info(f"Manual checkpoint loading: {do_manual}")
        return do_manual

    def manual_load_checkpoint(self):
        init_from_ema_weights = self.ckpt_load_settings.init_from_ema_weights
        ckpt = load_checkpoint(Path(self.restart_checkpoint_path))
        state_dict, ema = get_state_dict_from_checkpoint(
            ckpt, init_from_ema_weights=init_from_ema_weights
        )

        print(f"Restoring model and EMA weights from {self.restart_checkpoint_path}...")
        self.lightning_module.load_state_dict(
            state_dict, strict=self.ckpt_load_settings.strict_loading
        )

        self.lightning_module.ema.load_state_dict(ema)

        configured_ema_decay = self.model_config.settings.ema.decay
        loaded_ema_decay = self.lightning_module.ema.decay
        if configured_ema_decay != loaded_ema_decay:
            logger.info(
                "Overriding checkpoint EMA decay (%s) with config EMA decay (%s).",
                loaded_ema_decay,
                configured_ema_decay,
            )
        self.lightning_module.ema.decay = configured_ema_decay

        if self.ckpt_load_settings.restore_lr_scheduler:
            last_global_step = int(ckpt["global_step"])

            logger.info(f"Restoring last lr step {last_global_step}...")
            self.lightning_module.resume_last_lr_step(last_global_step)

        if self.ckpt_load_settings.restore_time_step:
            if "DataModule" in ckpt:
                logger.info("Restoring datamodule states...")
                self.lightning_data_module.load_state_dict(ckpt["DataModule"])

            logger.info("Restoring fit loop counters...")
            self.trainer.fit_loop.load_state_dict(ckpt["loops"]["fit_loop"])

    @cached_property
    def ckpt_path(self) -> str | None:
        # With preemption safe resume, always resume from last checkpoint
        # of the current wandb run
        if self.resume_existing_run:
            return "last"

        # If manually loading checkpoint, do not pass a path to trainer
        if self.do_manual_ckpt_loading:
            return None

        return self.restart_checkpoint_path

    @property
    def use_wandb(self):
        """Determine if WandB should be used.

        Returns:
            True if WandB configuration is provided
        """
        return self.logging_config.wandb_config

    def _wandb_setup(self) -> None:
        """Initialize WandB logging and store configuration files."""
        self.wandb = WandbHandler(
            self.logging_config.wandb_config,
            self.is_rank_zero,
            self.output_dir,
        )

        if self.is_rank_zero:
            if self.logging_config.log_grads:
                self.wandb.logger.watch(
                    self.lightning_module, log="gradients", log_graph=False
                )

            self.wandb.store_configs(
                self.experiment_config,
                self.data_module_config,
                self.model_config,
            )

    def _setup_logger(self) -> None:
        """Configure the logging settings.

        Sets the log level and log file path based on runner arguments.
        """
        log_level = self.logging_config.log_level
        if log_level is None:
            return

        log_level = log_level.upper()
        log_filepath = self.log_dir / "console_logs.log"
        logging.basicConfig(filename=log_filepath, level=log_level, filemode="w")

    @cached_property
    def loggers(self):
        """Retrieve the list of loggers to be used in the experiment."""
        _loggers = []
        if self.use_wandb:
            _loggers.append(self.wandb.logger)
        return _loggers

    @cached_property
    def callbacks(self):
        """Set up and return the list of training callbacks."""
        _callbacks = list(super().callbacks)

        _callbacks.append(RankSpecificSeedCallback(base_seed=self.seed))

        _checkpoint = self.checkpoint_config
        if _checkpoint is not None and self.pl_trainer_args.enable_checkpointing:
            _callbacks.append(ModelCheckpoint(**_checkpoint.model_dump()))

        if self.model_config.settings.debug.log_iteration_time:
            _callbacks.append(PredictTimer(output_dir=None))

        _log_lr = self.logging_config.log_lr
        if _log_lr and self.use_wandb:
            _callbacks.append(LearningRateMonitor(logging_interval="step"))

        return _callbacks


@contextlib.contextmanager
def skip_random_init():
    import openfold3.core.model.primitives.initialization as m

    def noop_init(*args, **kwargs):
        pass

    original_trunc_normal_init = m.trunc_normal_init_
    try:
        m.trunc_normal_init_ = noop_init
        yield
    finally:
        m.trunc_normal_init_ = original_trunc_normal_init


class InferenceExperimentRunner(ExperimentRunner):
    """Inference experiment builder."""

    experiment_config: InferenceExperimentConfig

    def __init__(
        self,
        experiment_config: InferenceExperimentConfig,
        num_diffusion_samples: int | None = None,
        num_model_seeds: int | None = None,
        use_msa_server: bool | None = None,
        use_templates: bool | None = None,
        output_dir: Path | None = None,
    ):
        super().__init__(experiment_config)

        self.experiment_config = experiment_config

        self.dataset_config_kwargs = experiment_config.dataset_config_kwargs
        self.inference_ckpt_path = experiment_config.inference_ckpt_path
        self.data_module_args = experiment_config.data_module_args
        self.seeds = experiment_config.experiment_settings.seeds
        self.output_writer_settings = experiment_config.output_writer_settings

        self.update_config_with_cli_args(
            num_diffusion_samples,
            num_model_seeds,
            output_dir,
            use_msa_server,
            use_templates,
        )
        msa_settings = experiment_config.msa_computation_settings
        intermediate_root = self.output_dir / INFERENCE_INTERMEDIATES_DIRNAME
        msa_settings._set_workspace_root(intermediate_root / MSA_INTERMEDIATE_DIRNAME)
        msa_settings.set_saved_output_root(self.output_dir / "msas")
        template_settings = experiment_config.template_preprocessor_settings
        template_settings._set_inference_output_directory(
            intermediate_root
            / TEMPLATE_INTERMEDIATE_DIRNAME
            / msa_settings.run_directory_name
        )

    def set_num_diffusion_samples(self, num_diffusion_samples: int) -> None:
        update_dict = {
            "architecture": {
                "shared": {
                    "diffusion": {"no_full_rollout_samples": num_diffusion_samples}
                }
            }
        }
        model_config = self.model_config
        model_config.update(update_dict)

    @cached_property
    def num_diffusion_samples(self) -> int:
        return self.model_config.architecture.shared.diffusion.no_full_rollout_samples

    @cached_property
    def lightning_module(self) -> pl.LightningModule:
        """Instantiate without random initialization to speed up inference setup."""
        with skip_random_init():
            return self.project_entry.runner(self.model_config, log_dir=self.log_dir)

    def update_config_with_cli_args(
        self,
        num_diffusion_samples: int | None,
        num_model_seeds: int | None,
        output_dir: Path | None,
        use_msa_server: bool | None = None,
        use_templates: bool | None = None,
    ):
        """Updates configuration given command line args.

        ``use_msa_server`` and ``use_templates`` are tri-state: ``None`` means the
        argument was not provided, so the runner yaml / config value is left as-is.
        An explicit ``True`` or ``False`` overrides the yaml / config value.
        """
        if output_dir:
            self.experiment_config.experiment_settings.output_dir = output_dir

        if num_diffusion_samples:
            logger.info(f"Set diffusion samples to {num_diffusion_samples}")
            self.set_num_diffusion_samples(num_diffusion_samples)

        if num_model_seeds:
            # Start from configured seed
            configured_seeds = self.experiment_config.experiment_settings.seeds
            if isinstance(configured_seeds, int):
                start_seed = configured_seeds
            else:
                start_seed = configured_seeds[0] if configured_seeds else 42
            self.seeds = generate_seeds(start_seed, num_model_seeds)

        if use_msa_server is not None:
            self.experiment_config.experiment_settings.use_msa_server = use_msa_server

        if use_templates is not None:
            self.experiment_config.experiment_settings.use_templates = use_templates

    @cached_property
    def use_msa_server(self) -> bool:
        return self.experiment_config.experiment_settings.use_msa_server

    @cached_property
    def use_templates(self) -> bool:
        return self.experiment_config.experiment_settings.use_templates

    def remove_completed_queries_from_query_set(self, inference_query_set):
        """Returns a new inference query set with previously completed runs removed."""

        completed_structures = []
        structure_format = self.output_writer_settings.structure_format

        for query_id in inference_query_set.queries:
            ## a structure must be present for all seeds and all diffusion samples
            ## to count as completed
            structure_exists = True
            for seed in self.seeds:
                output_subdir = self.output_dir / query_id / f"seed_{seed}"
                for s in range(self.num_diffusion_samples):
                    file_prefix = (
                        output_subdir / f"{query_id}_seed_{seed}_sample_{s + 1}"
                    )
                    structure_file = Path(f"{file_prefix}_model.{structure_format}")
                    structure_exists = structure_file.exists() and structure_exists

            if structure_exists:
                completed_structures.append(query_id)

        logger.info(
            "Skipping existing structures is enabled. Will skip "
            f"the following {len(completed_structures)} structures:"
            f" {completed_structures}"
        )

        deduplicated_queries = {
            q_id: q
            for q_id, q in inference_query_set.queries.items()
            if q_id not in completed_structures
        }
        deduplicated_inference_set = InferenceQuerySet(
            seeds=inference_query_set.seeds, queries=deduplicated_queries
        )

        return deduplicated_inference_set

    def _load_state_dict_with_version_validation(self, state_dict: dict) -> None:
        """Validate checkpoint keys, warning if only version_tensor is missing."""
        # perform the key check manually.
        model_keys = set(self.lightning_module.state_dict().keys())
        ckpt_keys = set(state_dict.keys())
        missing = model_keys - ckpt_keys
        unexpected = ckpt_keys - model_keys

        # warns on missing version tensor
        if missing == {"model.version_tensor"} and not unexpected:
            logger.warning(
                "No version_tensor found for this checkpoint. "
                "Assuming the user knows the given checkpoint parameters are compatible"
                " with the model, continuing..."
            )
            self.lightning_module.load_state_dict(state_dict, strict=False)
            return

        elif missing or unexpected:
            raise ValueError(
                f"Checkpoint state_dict keys do not match model state_dict keys. "
                f"Missing keys: {missing}, Unexpected keys: {unexpected}"
            )

        # raise error if version tensor is present but does not match
        loaded_model_version = state_dict.get("model.version_tensor")
        current_model_verison = OF3_MODEL_VERSION
        if not torch.equal(loaded_model_version, current_model_verison):
            raise ValueError(
                f"Loaded checkpoint model version ({loaded_model_version}) does not"
                f" match current model version ({current_model_verison})."
                f" Please verify your checkpoint selection."
            )
        self.lightning_module.load_state_dict(state_dict, strict=True)
        return

    def setup(self) -> None:
        """Set up environment and load checkpoints."""
        super().setup()
        self._log_experiment_config()
        self._log_model_config()
        logger.info(f"Loading weights from {self.ckpt_path}")
        ckpt = load_checkpoint(self.ckpt_path)
        state_dict, _ = get_state_dict_from_checkpoint(ckpt, init_from_ema_weights=True)
        self._load_state_dict_with_version_validation(state_dict)

    def run(self, inference_query_set) -> None:
        """Set up the experiment environment."""
        self.inference_query_set = inference_query_set
        if self.experiment_config.experiment_settings.skip_existing:
            inference_query_set = self.remove_completed_queries_from_query_set(
                inference_query_set
            )
            if len(inference_query_set.queries) < 1:
                logger.warning("All structures have completed. Quitting")
                return

        self.inference_query_set = inference_query_set
        logger.info("Beginning inference prediction")
        self.trainer.predict(
            model=self.lightning_module,
            datamodule=self.lightning_data_module,
            return_predictions=False,
        )

    @cached_property
    def callbacks(self):
        """Set up prediction writer callback."""
        _callbacks = list(super().callbacks)
        _callbacks.extend(
            [
                OF3OutputWriter(
                    output_dir=self.output_dir,
                    **self.output_writer_settings.model_dump(),
                ),
                PredictTimer(self.output_dir),
                LogInferenceQuerySet(self.output_dir),
            ]
        )
        return _callbacks

    @cached_property
    def data_module_config(self):
        inference_config = InferenceJobConfig(
            query_set=self.inference_query_set,
            seeds=self.seeds,
            ccd_file_path=self.dataset_config_kwargs.ccd_file_path,
            msa=self.dataset_config_kwargs.msa,
            template=self.dataset_config_kwargs.template,
            template_preprocessor_settings=self.experiment_config.template_preprocessor_settings,
            pocket_sampling=self.dataset_config_kwargs.pocket_sampling,
        )
        inference_spec = InferenceDatasetSpec(config=inference_config)
        return DataModuleConfig(
            datasets=[inference_spec], **self.data_module_args.model_dump()
        )

    @cached_property
    def lightning_data_module(self):
        return InferenceDataModule(
            self.data_module_config,
            use_msa_server=self.use_msa_server,
            use_templates=self.use_templates,
            msa_computation_settings=self.experiment_config.msa_computation_settings,
        )

    @cached_property
    def ckpt_path(self):
        """Get the checkpoint path for the model."""
        return self.inference_ckpt_path

    @rank_zero_only
    def _log_experiment_config(self):
        """Record the experiment config used for this run."""
        log_path = self.output_dir / "experiment_config.json"
        log_path.write_text(self.experiment_config.model_dump_json(indent=4))

    @rank_zero_only
    def _log_model_config(self):
        """Records the mlc.ConfigDict of the model configuration."""
        log_path = self.output_dir / "model_config.json"
        with open(log_path, "w") as fp:
            fp.write(self.model_config.to_json_best_effort(indent=4))

    def _cleanup_template_intermediates(self) -> None:
        """Remove the template directory created by this run."""
        template_settings = self.experiment_config.template_preprocessor_settings
        path = template_settings._run_owned_output_directory
        if path is None:
            return
        with contextlib.suppress(FileNotFoundError):
            shutil.rmtree(path)
        template_settings._record_output_directory_removed()

    def cleanup_msa_workspace(self):
        """Remove the temporary MSA workspace created by this run."""
        msa_settings = self.experiment_config.msa_computation_settings
        try:
            msa_settings.cleanup_workspace()
        except OSError:
            logger.warning(
                "Could not remove temporary MSA workspace for run %s",
                msa_settings.run_directory_name,
                exc_info=True,
            )

    def cleanup_intermediates(self) -> None:
        """Remove the temporary directories created by this inference run."""
        self.cleanup_msa_workspace()
        msa_settings = self.experiment_config.msa_computation_settings
        if self.use_templates and msa_settings.cleanup_msa_dir:
            try:
                self._cleanup_template_intermediates()
            except OSError:
                logger.warning(
                    "Could not remove template intermediates for run %s",
                    msa_settings.run_directory_name,
                    exc_info=True,
                )

    def cleanup(self):
        """Remove temporary inference files and the empty log directory."""
        self.cleanup_intermediates()

        if self.is_rank_zero and self.log_dir.is_dir() and not os.listdir(self.log_dir):
            print("Removing empty log directory...")
            self.log_dir.rmdir()


class WandbHandler:
    """Handles WandB logger initialization and configuration storage.

    This class is responsible for setting up the WandB logger and saving
    the experiment configurations to WandB.
    """

    def __init__(
        self,
        wandb_args: BaseModel | None,
        is_rank_zero: bool,
        output_dir: Path,
    ):
        """Initialize the WandbHandler.

        Args:
            wandb_args: The WandB related configuration.
            is_rank_zero: True if the current process is rank zero.
            output_dir: The directory to store WandB files.
        """
        self.wandb_args = wandb_args
        self.output_dir = output_dir
        self.is_rank_zero = is_rank_zero
        self._logger = None

    def _init_logger(self) -> None:
        """Initialize the wandb environment and create the WandbLogger."""
        if self.wandb_args is None:
            raise ValueError("wandb_args must be provided to use wandb logger")

        wandb_init_dict = dict(
            project=self.wandb_args.project,
            entity=self.wandb_args.entity,
            group=self.wandb_args.group,
            name=self.wandb_args.experiment_name,
            dir=self.output_dir,
            resume="allow",
            reinit=True,
            id=self.wandb_args.id,
        )

        # Only initialize wandb for rank zero worker or
        # each worker could generate a different id.
        # Usually handled by WandbLogger, but have seen cases
        # where it fails to initialize properly.
        if self.is_rank_zero:
            wandb.run = wandb.init(**wandb_init_dict)

        self._logger = WandbLogger(
            **wandb_init_dict,
            save_dir=self.output_dir,
            log_model=False,
        )

    @property
    def logger(self) -> WandbLogger:
        """Return the WandB logger instance. The logger is initialized
        on first access."""
        if self._logger is None:
            self._init_logger()
        assert self._logger is not None
        return self._logger

    @cached_property
    def run_exists(self) -> bool:
        wandb_ckpt_dir = (
            Path(self.output_dir)
            / self.wandb_args.project
            / self.wandb_args.id
            / "checkpoints"
        )
        return wandb_ckpt_dir.is_dir() and any(wandb_ckpt_dir.iterdir())

    def store_configs(
        self,
        runner_args: TrainingExperimentConfig,
        data_module_config: DataModuleConfig,
        model_config: mlc.ConfigDict,
    ) -> None:
        """Store experiment configuration files to the WandB run directory.

        This method saves the pip freeze output, runner configuration,
        data module configuration, and model configuration as files in
        the WandB run.

        Args:
            runner_args: The runner configuration.
            data_module_config: The configuration for the data module.
            model_config: The configuration for the model.
        """

        wandb_experiment = self.logger.experiment
        # Save pip environment to wandb

        freeze_path = os.path.join(wandb_experiment.dir, "package_versions.txt")
        os.system(f"{sys.executable} -m pip freeze > {freeze_path}")
        wandb_experiment.save(f"{freeze_path}")

        # user given runner yaml
        runner_yaml_path = os.path.join(wandb_experiment.dir, "runner.json")
        with open(runner_yaml_path, "w") as fp:
            fp.write(runner_args.model_dump_json(indent=4))
        wandb_experiment.save(runner_yaml_path)

        # save the deepspeed config if it exists
        if runner_args.pl_trainer_args.deepspeed_config_path:
            wandb_experiment.save(runner_args.pl_trainer_args.deepspeed_config_path)

        # Save data module config
        data_config_path = os.path.join(wandb_experiment.dir, "data_config.json")
        with open(data_config_path, "w") as fp:
            fp.write(data_module_config.model_dump_json(indent=4))
        wandb_experiment.save(data_config_path)

        # Save model config
        model_config_path = os.path.join(wandb_experiment.dir, "model_config.json")
        with open(model_config_path, "w") as fp:
            json.dump(model_config.to_dict(), fp, indent=4)
        wandb_experiment.save(model_config_path)
