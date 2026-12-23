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

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import ml_collections as mlc
import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

import openfold3.core.model.primitives.initialization as initialization
from openfold3 import run_openfold, setup_openfold
from openfold3.core.config import config_utils
from openfold3.core.data.framework.data_module import DataModuleConfig
from openfold3.core.utils.callbacks import SecondsPerIterationProgressBar
from openfold3.entry_points.experiment_runner import (
    InferenceExperimentRunner,
    TrainingExperimentRunner,
    WandbHandler,
    _accelerator_will_use_mps,
    skip_random_init,
)
from openfold3.entry_points.parameters import (
    CHECKPOINT_ROOT_FILENAME,
    DEFAULT_CHECKPOINT_NAME,
    LEGACY_CHECKPOINTS,
    OPENFOLD_MODEL_CHECKPOINT_REGISTRY,
    CheckpointEntry,
)
from openfold3.entry_points.validator import (
    CheckpointConfig,
    InferenceExperimentConfig,
    LoggingConfig,
    PlTrainerArgs,
    TrainingExperimentConfig,
    TrainingExperimentSettings,
    WandbConfig,
)
from openfold3.projects.of3_all_atom.config.inference_query_format import (
    InferenceQuerySet,
)
from openfold3.projects.of3_all_atom.project_entry import (
    ModelUpdate,
    OF3ProjectEntry,
    TrainingModelUpdate,
)
from openfold3.setup_openfold import OpenFoldSetupConfig


@pytest.fixture
def dummy_ckpt_file(tmp_path: Path) -> Path:
    dummy_ckpt = tmp_path / "dummy.ckpt"
    dummy_ckpt.write_text("dummy content")
    return dummy_ckpt


@pytest.fixture
def minimal_query_json(tmp_path: Path) -> Path:
    query_json = tmp_path / "query.json"
    query_json.write_text(
        '{"queries":{"query":{"chains":[{"molecule_type":"protein",'
        '"chain_ids":["A"],"sequence":"TEST"}]}}}'
    )
    return query_json


def _create_fake_file(path: Path) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("dummy content")


def _reserve_template_output(expt_config: InferenceExperimentConfig) -> Path:
    settings = expt_config.template_preprocessor_settings
    settings.ensure_output_directories()
    assert settings.output_directory is not None
    return settings.output_directory


def _fake_download_s3_file(unused_bucket: str, unused_key: str, local_path: Path):
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.touch()


class TestTrainingExperiment:
    @pytest.fixture
    def expt_runner(self, tmp_path):
        """Minimal runner yaml containing only dataset configs."""
        test_dummy_file = tmp_path / "test.json"
        test_dummy_file.write_text("test")
        # Only the paths are checked when the config is read
        template_store = tmp_path / "pdb_full.sqlite"
        template_metadata = tmp_path / "template_metadata.sqlite"
        template_store.touch()
        template_metadata.touch()

        test_yaml_str = textwrap.dedent(f"""\
            data_module_args:
                data_seed: 114
                num_workers: 0

            model_update:
                presets:
                    - train
                custom:
                    settings:
                        model_selection_weight_scheme: fine_tuning
                    architecture:
                        shared:
                            diffusion:
                                no_samples: 32

            dataset_configs:
                train:
                    weighted-pdb:
                        dataset_class: WeightedPDBDataset
                        weight: 1
                        config:
                            debug_mode: true
                            crop:
                                token_crop:
                                    token_budget: 640
                                chain_crop:
                                    enabled: true
                                    n_chains: 25
                            loss:
                                bond: 4.0
                                smooth_lddt: 0.0

                validation:
                    val-weighted-pdb:
                        dataset_class: ValidationPDBDataset
                        config:
                            template:
                                n_templates: 4

            dataset_paths:
                weighted-pdb:
                    alignments_directory: null
                    alignment_db_directory: null
                    alignment_array_directory: {tmp_path}
                    target_structures_directory: {tmp_path}
                    target_structure_file_format: npz
                    dataset_cache_file: {test_dummy_file}
                    reference_molecule_directory: {tmp_path}
                    template_alignment_db_path: {template_store}
                    template_metadata_path: {template_metadata}
                    template_structure_array_directory: {tmp_path}
                    template_structures_directory: null
                    template_file_format: pkl
                    ccd_file: null

                val-weighted-pdb:
                    alignments_directory: null
                    alignment_db_directory: null
                    alignment_array_directory: {tmp_path}
                    target_structures_directory: {tmp_path}
                    target_structure_file_format: npz
                    dataset_cache_file: {test_dummy_file}
                    reference_molecule_directory: {tmp_path}
                    template_alignment_db_path: {template_store}
                    template_metadata_path: {template_metadata}
                    template_structure_array_directory: {tmp_path}
                    template_structures_directory: null
                    template_file_format: pkl
                    ccd_file: null
                """)
        test_yaml_file = tmp_path / "runner.yml"
        test_yaml_file.write_text(test_yaml_str)

        expt_config = TrainingExperimentConfig.model_validate(
            config_utils.load_yaml(test_yaml_file)
        )

        expt_runner = TrainingExperimentRunner(expt_config)
        expt_runner.setup()
        return expt_runner

    def test_model_config_update(self, expt_runner):
        assert (
            expt_runner.model_config.settings.model_selection_weight_scheme
            == "fine_tuning"
        )
        assert expt_runner.model_config.architecture.shared.diffusion.no_samples == 32
        # Check that default settings are not overwritten
        # See openfold3.projects.of3_all_atom.config.model_config
        assert (
            expt_runner.model_config.settings.memory.eval.per_sample_token_cutoff == 750
        )

    def test_model(self, expt_runner):
        # Check model creation

        assert expt_runner.lightning_module.model
        assert (
            expt_runner.lightning_module.model.aux_heads.distogram.linear.in_features
            == 128
        )

    def test_data_module(self, expt_runner):
        # Check data_module creation
        assert expt_runner.data_module_config.data_seed == 114

        assert len(expt_runner.data_module_config.datasets) == 2
        assert expt_runner.data_module_config.datasets[0].name == "weighted-pdb"
        assert expt_runner.data_module_config.datasets[1].name == "val-weighted-pdb"

        weighted_pdb_spec = expt_runner.data_module_config.datasets[0]
        assert weighted_pdb_spec.weight == 1
        assert weighted_pdb_spec.config.crop.token_crop.token_budget == 640
        assert weighted_pdb_spec.config.crop.chain_crop.enabled is True
        assert weighted_pdb_spec.config.crop.chain_crop.n_chains == 25

    @pytest.mark.parametrize("pl_checkpoint_option", [None, "last", "hpc", "registry"])
    def test_pl_checkpoint_load_options(self, pl_checkpoint_option):
        expt_config = TrainingExperimentSettings.model_validate(
            {"restart_checkpoint_path": pl_checkpoint_option}
        )
        assert expt_config.restart_checkpoint_path == pl_checkpoint_option

    def test_pl_checkpoint_load_from_path(self, tmp_path):
        dummy_ckpt = tmp_path / "dummy.ckpt"
        dummy_ckpt.write_text("test")
        expt_config = TrainingExperimentSettings.model_validate(
            {"restart_checkpoint_path": str(dummy_ckpt)}
        )
        assert expt_config.restart_checkpoint_path == str(dummy_ckpt)

        # check that loading fails when given an invalid string / path
        non_existant_path = "nonexistant.ckpt"
        with pytest.raises(ValueError):
            TrainingExperimentSettings.model_validate(
                {"restart_checkpoint_path": non_existant_path}
            )

    @pytest.mark.parametrize(
        "data_seed, model_seed, expected_data_seed", [(114, 42, 114), (None, 123, 123)]
    )
    def test_synchronize_seeds_respects_data_seed(
        self, data_seed, model_seed, expected_data_seed, tmp_path
    ):
        test_yaml_str = textwrap.dedent(f"""\
            experiment_settings:
                seed: {model_seed}
            """)

        if data_seed:
            test_yaml_str += textwrap.dedent(f"""\
                    data_module_args:
                        data_seed: {data_seed}
            """)

        test_yaml_file = tmp_path / "runner.yml"
        test_yaml_file.write_text(test_yaml_str)

        expt_config = TrainingExperimentConfig(
            dataset_paths={},
            dataset_configs={},
            **config_utils.load_yaml(test_yaml_file),
        )
        assert expt_config.experiment_settings.seed == model_seed
        assert expt_config.data_module_args.data_seed == expected_data_seed


class TestModelUpdate:
    def test_bad_model_update_fails(self):
        """Verify that a model update that has an invalid field is not allowed."""
        model_update = ModelUpdate(custom={"nonexistant_field": "bad"})
        project_entry = OF3ProjectEntry()

        with pytest.raises(KeyError, match="config is locked"):
            project_entry.get_model_config_with_update(model_update)

    def test_low_mem_model_config_preset(self, tmp_path, dummy_ckpt_file):
        test_dummy_file = tmp_path / "test.json"
        test_dummy_file.write_text("test")

        test_yaml_str = textwrap.dedent("""\
            data_module_args:
                data_seed: 114

            model_update:
                presets:
                    - predict
                    - low_mem
            """)

        test_yaml_file = tmp_path / "runner.yml"
        test_yaml_file.write_text(test_yaml_str)

        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            **config_utils.load_yaml(test_yaml_file),
        )

        expt_runner = InferenceExperimentRunner(expt_config)
        model_cfg = expt_runner.model_config

        # check that inference mode set correctly
        assert not model_cfg.architecture.msa.msa_module_embedder.subsample_main_msa
        assert model_cfg.architecture.msa.msa_module_embedder.subsample_all_msa

        # check low memory settings set correctly
        assert model_cfg.settings.memory.eval.chunk_size == 1024
        assert model_cfg.settings.memory.eval.offload_inference.confidence_heads
        assert model_cfg.settings.memory.eval.offload_inference.token_cutoff == 0

        # test existing setting in experiment runner is not overwritten
        assert not model_cfg.settings.memory.eval.use_lma

    def test_model_update_with_pae_enabled_triggers_warning(self):
        with patch(
            "openfold3.projects.of3_all_atom.project_entry.logger"
        ) as mock_logger:
            ModelUpdate.model_validate({"presets": ["predict", "pae_enabled"]})
        warning_messages = [call.args[0] for call in mock_logger.warning.call_args_list]
        assert any("model preset is deprecated" in msg for msg in warning_messages)

    def test_mps_preset_applied_for_default_accelerator(self, dummy_ckpt_file):
        """Default pl_trainer_args.accelerator ("gpu") resolves to MPS
        whenever MPS is available, so the mps preset must apply even without
        an explicit accelerator: mps override.
        """
        expt_config = InferenceExperimentConfig(inference_ckpt_path=dummy_ckpt_file)
        expt_runner = InferenceExperimentRunner(expt_config)

        with patch(
            "openfold3.entry_points.experiment_runner._accelerator_will_use_mps",
            return_value=True,
        ):
            model_cfg = expt_runner.model_config

        assert not model_cfg.settings.memory.eval.use_triton_triangle_kernels
        assert not model_cfg.settings.memory.eval.offload_inference.msa_module
        assert model_cfg.architecture.msa.msa_module.clear_cache_between_blocks
        assert model_cfg.architecture.pairformer.clear_cache_between_blocks
        assert model_cfg.architecture.template.template_pair_stack.clear_cache_between_blocks

    def test_mps_preset_not_applied_when_mps_wont_run(self, dummy_ckpt_file):
        expt_config = InferenceExperimentConfig(inference_ckpt_path=dummy_ckpt_file)
        expt_runner = InferenceExperimentRunner(expt_config)

        with patch(
            "openfold3.entry_points.experiment_runner._accelerator_will_use_mps",
            return_value=False,
        ):
            model_cfg = expt_runner.model_config

        assert model_cfg.settings.memory.eval.use_triton_triangle_kernels
        assert not model_cfg.architecture.msa.msa_module.clear_cache_between_blocks
        assert not model_cfg.architecture.pairformer.clear_cache_between_blocks


class TestAcceleratorWillUseMps:
    """_accelerator_will_use_mps mirrors PyTorch Lightning's own accelerator
    resolution, so MPS-specific defaults aren't silently skipped when a user
    runs with the default ("gpu") or "auto" instead of explicitly typing
    "mps".
    """

    @pytest.mark.parametrize("accelerator", ["cpu", "cuda"])
    def test_explicit_non_mps_accelerator_never_matches(self, accelerator):
        with patch(
            "pytorch_lightning.accelerators.MPSAccelerator.is_available",
            return_value=True,
        ):
            assert not _accelerator_will_use_mps(accelerator)

    @pytest.mark.parametrize("mps_available", [True, False])
    @pytest.mark.parametrize("accelerator", ["mps", "gpu", "auto"])
    def test_resolving_accelerator_follows_mps_availability(
        self, accelerator, mps_available
    ):
        with patch(
            "pytorch_lightning.accelerators.MPSAccelerator.is_available",
            return_value=mps_available,
        ):
            assert _accelerator_will_use_mps(accelerator) is mps_available


TEST_CHECKPOINT_FILENAME = "of3-{epoch}"  # differs from the CheckpointConfig default


class TestTrainerCallbackFlags:
    """enable_progress_bar and enable_checkpointing control the callbacks
    OpenFold3 adds."""

    @staticmethod
    def _training_runner(
        output_dir: Path, pl_trainer_args: dict[str, object]
    ) -> TrainingExperimentRunner:
        expt_config = TrainingExperimentConfig(
            dataset_paths={},
            dataset_configs={},
            experiment_settings=TrainingExperimentSettings(output_dir=output_dir),
            pl_trainer_args=PlTrainerArgs.model_validate(
                {"accelerator": "cpu", **pl_trainer_args}
            ),
            checkpoint_config=CheckpointConfig(filename=TEST_CHECKPOINT_FILENAME),
        )
        return TrainingExperimentRunner(expt_config)

    @pytest.mark.parametrize(
        "pl_trainer_args, expect_progress_bar",
        [
            ({}, True),
            ({"enable_progress_bar": True}, True),
            ({"enable_progress_bar": False}, False),
        ],
    )
    def test_inference_progress_bar(
        self, dummy_ckpt_file, pl_trainer_args, expect_progress_bar
    ):
        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            pl_trainer_args=PlTrainerArgs.model_validate(pl_trainer_args),
        )
        callbacks = InferenceExperimentRunner(expt_config).callbacks
        has_progress_bar = any(
            isinstance(c, SecondsPerIterationProgressBar) for c in callbacks
        )
        assert has_progress_bar == expect_progress_bar

    @pytest.mark.parametrize(
        "pl_trainer_args, expect_checkpoint, expect_progress_bar",
        [
            ({}, True, True),
            ({"enable_checkpointing": True}, True, True),
            ({"enable_checkpointing": False}, False, True),
            ({"enable_progress_bar": False}, True, False),
        ],
    )
    def test_training_trainer_callbacks(
        self, tmp_path, pl_trainer_args, expect_checkpoint, expect_progress_bar
    ):
        runner = self._training_runner(tmp_path, pl_trainer_args)
        checkpoints = [c for c in runner.callbacks if isinstance(c, ModelCheckpoint)]
        if expect_checkpoint:
            assert len(checkpoints) == 1
            assert checkpoints[0].filename == TEST_CHECKPOINT_FILENAME
        else:
            assert checkpoints == []
        has_progress_bar = any(
            isinstance(c, SecondsPerIterationProgressBar) for c in runner.callbacks
        )
        assert has_progress_bar == expect_progress_bar

        # Lightning accepts the callbacks together with the flags
        trainer = runner.trainer
        if not expect_checkpoint:
            assert trainer.checkpoint_callbacks == []

    @pytest.mark.parametrize(
        "experiment_settings, match",
        [
            ({"restart_checkpoint_path": "last"}, "explicit checkpoint file"),
            ({"preemption_safe_resume": True}, "preemption_safe_resume requires"),
        ],
    )
    def test_resume_without_checkpointing_rejected(
        self, tmp_path, experiment_settings, match
    ):
        with pytest.raises(ValueError, match=match):
            TrainingExperimentConfig(
                dataset_paths={},
                dataset_configs={},
                experiment_settings=TrainingExperimentSettings(
                    output_dir=tmp_path, **experiment_settings
                ),
                pl_trainer_args=PlTrainerArgs(enable_checkpointing=False),
                logging_config=LoggingConfig(
                    wandb_config=WandbConfig(project="p", id="run")
                ),
            )

    def test_explicit_restart_without_checkpointing_accepted(self, tmp_path):
        ckpt = tmp_path / "restart.ckpt"
        ckpt.touch()
        expt_config = TrainingExperimentConfig(
            dataset_paths={},
            dataset_configs={},
            experiment_settings=TrainingExperimentSettings(
                output_dir=tmp_path, restart_checkpoint_path=str(ckpt)
            ),
            pl_trainer_args=PlTrainerArgs(enable_checkpointing=False),
        )
        assert expt_config.experiment_settings.restart_checkpoint_path == str(ckpt)


class TestPlTrainerArgsPassthrough:
    """pl_trainer_args reach pl.Trainer, with OpenFold3's defaults applied."""

    # Non-default clip val so we're sure the value is coming from the test
    _CLIP_VAL = (
        OF3ProjectEntry()
        .get_model_config_with_update(ModelUpdate(presets=["train"]))
        .settings.gradient_clipping.clip_val
        + 1
    )

    @staticmethod
    def _pl_trainer_kwargs(
        ckpt: Path, pl_trainer_args: dict[str, object]
    ) -> dict[str, object]:
        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=ckpt,
            pl_trainer_args=PlTrainerArgs.model_validate(pl_trainer_args),
        )
        with patch("pytorch_lightning.Trainer") as mock_trainer:
            _ = InferenceExperimentRunner(expt_config).trainer
        mock_trainer.assert_called_once()
        return dict(mock_trainer.call_args.kwargs)

    @staticmethod
    def _training_config(
        output_dir: Path,
        pl_trainer_args: dict[str, object],
        gradient_clipping: dict[str, object] | None = None,
    ) -> TrainingExperimentConfig:
        """Training config on CPU; gradient_clipping overrides the train
        preset's model settings."""
        custom = {}
        if gradient_clipping is not None:
            custom = {"settings": {"gradient_clipping": gradient_clipping}}
        return TrainingExperimentConfig(
            dataset_paths={},
            dataset_configs={},
            experiment_settings=TrainingExperimentSettings(output_dir=output_dir),
            pl_trainer_args=PlTrainerArgs.model_validate(
                {"accelerator": "cpu", **pl_trainer_args}
            ),
            model_update=TrainingModelUpdate(custom=custom),
        )

    def test_openfold3_defaults(self, dummy_ckpt_file):
        kwargs = self._pl_trainer_kwargs(dummy_ckpt_file, {})
        expected = {
            "max_epochs": 1000,
            "accelerator": "gpu",
            "precision": "32-true",
            "num_nodes": 1,
            "devices": 1,
            "log_every_n_steps": 1,
            "enable_model_summary": False,
            "enable_progress_bar": True,
            "enable_checkpointing": True,
            "accumulate_grad_batches": 1,
            "gradient_clip_val": None,
            "gradient_clip_algorithm": None,
            "use_distributed_sampler": True,
        }
        assert {k: kwargs[k] for k in expected} == expected

    def test_openfold3_only_settings_not_passed(self, dummy_ckpt_file):
        kwargs = self._pl_trainer_kwargs(dummy_ckpt_file, {})
        for name in (
            "deepspeed_config_path",
            "distributed_timeout",
            "mpi_plugin",
            "cluster_environment",
        ):
            assert name not in kwargs

    @pytest.mark.parametrize(
        "pl_trainer_args",
        [
            {"num_sanity_val_steps": 0},
            {"deterministic": True},
            {"enable_checkpointing": False},
            {"profiler": "simple"},
            {"max_epochs": -1, "log_every_n_steps": 50},
        ],
    )
    def test_user_values_passed_through(self, dummy_ckpt_file, pl_trainer_args):
        kwargs = self._pl_trainer_kwargs(dummy_ckpt_file, pl_trainer_args)
        assert {k: kwargs[k] for k in pl_trainer_args} == pl_trainer_args

    @pytest.mark.parametrize(
        "name", ["default_root_dir", "strategy", "callbacks", "logger"]
    )
    def test_runner_managed_args_rejected(self, name):
        with pytest.raises(ValueError, match="cannot be set"):
            PlTrainerArgs(**{name: None})

    def test_profiler_conflict_rejected(self, dummy_ckpt_file):
        with pytest.raises(ValueError, match="not both"):
            InferenceExperimentConfig(
                inference_ckpt_path=dummy_ckpt_file,
                pl_trainer_args={"profiler": "simple"},
                profiler={"enabled": True},
            )

    @pytest.mark.parametrize(
        "per_sample_clipping, pl_trainer_args, conflicts",
        [
            (True, {"gradient_clip_val": _CLIP_VAL}, True),
            (True, {"gradient_clip_algorithm": "norm"}, True),
            (
                False,
                {"gradient_clip_val": _CLIP_VAL, "gradient_clip_algorithm": "norm"},
                False,
            ),
            (False, {"gradient_clip_val": _CLIP_VAL + 1}, True),
            (False, {"gradient_clip_algorithm": "value"}, True),
        ],
    )
    def test_training_gradient_clipping_conflict(
        self, tmp_path, per_sample_clipping, pl_trainer_args, conflicts
    ):
        expt_config = self._training_config(
            tmp_path,
            pl_trainer_args,
            {"per_sample_clipping": per_sample_clipping, "clip_val": self._CLIP_VAL},
        )
        if conflicts:
            with pytest.raises(ValueError, match="conflicts with the settings implied"):
                TrainingExperimentRunner(expt_config)
        else:
            TrainingExperimentRunner(expt_config)

    @pytest.mark.parametrize("per_sample_clipping", [True, False])
    def test_dumped_training_config_reloads(self, tmp_path, per_sample_clipping):
        """The config dumped after the runner rewrites gradient clipping (as in
        the wandb runner.json) can be loaded again."""
        runner = TrainingExperimentRunner(
            self._training_config(
                tmp_path,
                {},
                {
                    "per_sample_clipping": per_sample_clipping,
                    "clip_val": self._CLIP_VAL,
                },
            )
        )
        dumped = runner.experiment_config.model_dump_json()
        TrainingExperimentRunner(TrainingExperimentConfig.model_validate_json(dumped))

    def test_training_without_distributed_sampler_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="use_distributed_sampler"):
            self._training_config(tmp_path, {"use_distributed_sampler": False})

    def test_inference_without_distributed_sampler_passed_through(
        self, dummy_ckpt_file
    ):
        kwargs = self._pl_trainer_kwargs(
            dummy_ckpt_file, {"use_distributed_sampler": False}
        )
        assert kwargs["use_distributed_sampler"] is False

    @pytest.mark.parametrize("devices", [-1, 0])
    def test_non_positive_devices_rejected(self, devices):
        with pytest.raises(ValueError, match="positive number of devices"):
            PlTrainerArgs(devices=devices)

    @pytest.mark.parametrize("devices", ["auto", [0, 1]])
    def test_non_int_devices_rejected(self, devices):
        with pytest.raises(ValueError, match="devices"):
            PlTrainerArgs.model_validate({"devices": devices})

    @pytest.mark.parametrize("devices", [1, 8])
    def test_positive_devices_passed_through(self, dummy_ckpt_file, devices):
        kwargs = self._pl_trainer_kwargs(dummy_ckpt_file, {"devices": devices})
        assert kwargs["devices"] == devices


class DummyWandbExperiment:
    def __init__(self, directory):
        self.dir = directory
        self.saved_files = []

    def save(self, filepath):
        self.saved_files.append(filepath)


class DummyWandbLogger:
    def __init__(self, experiment):
        self.experiment = experiment


class TestWandbHandler(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.wandb_args = WandbConfig.model_validate(
            {
                "project": "test_project",
                "entity": "test_entity",
                "group": "test_group",
                "experiment_name": "test_experiment",
                "offline": True,
                "id": "test_id",
            }
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    @patch("wandb.init")
    def test_init_logger(self, mock_wandb_init):
        # Test that the logger is initialized and wandb.init is called for rank-zero.
        _wandb_handler = WandbHandler(
            self.wandb_args, is_rank_zero=True, output_dir=Path(".")
        )
        _wandb_handler._init_logger()
        self.assertIsNotNone(_wandb_handler.logger)
        mock_wandb_init.assert_called_once()

    @patch("wandb.init")
    def test_wandb_is_called_on_logger(self, mock_wandb_init):
        # Test that the logger is initialized and wandb.init is called for rank-zero.
        _wandb_handler = WandbHandler(
            self.wandb_args, is_rank_zero=True, output_dir=Path(".")
        )
        assert isinstance(_wandb_handler.logger, WandbLogger)
        mock_wandb_init.assert_called_once()

    @patch("os.system", return_value=0)
    def test_store_configs_creates_files(self, mock_os_system):
        _wandb_handler = WandbHandler(
            self.wandb_args, is_rank_zero=True, output_dir=Path(self.temp_dir)
        )

        # Create dummy configuration objects with a to_dict() method.
        dummy_runner_args = TrainingExperimentConfig(
            dataset_configs={}, dataset_paths={}
        )
        dummy_data_module_config = DataModuleConfig(datasets=[])
        dummy_model_config = mlc.ConfigDict({"model": "dummy"})

        # Set up a dummy experiment with our temporary directory.
        dummy_experiment = DummyWandbExperiment(self.temp_dir)
        dummy_logger = DummyWandbLogger(dummy_experiment)
        _wandb_handler._logger = dummy_logger

        _wandb_handler.store_configs(
            dummy_runner_args, dummy_data_module_config, dummy_model_config
        )

        expected_files = [
            "package_versions.txt",
            "runner.json",
            "data_config.json",
            "model_config.json",
        ]
        expected_files = [
            os.path.join(self.temp_dir, fname) for fname in expected_files
        ]
        assert set(dummy_experiment.saved_files) == set(expected_files)

        for fpath in expected_files:
            if fpath.endswith("package_versions.txt"):
                # Ignore this file, since i am patching its generation
                continue

            with open(fpath) as f:
                data = json.load(f)
                if fpath.endswith("runner.json"):
                    self.assertEqual(data, dummy_runner_args.model_dump(mode="json"))
                elif fpath.endswith("data_config.json"):
                    self.assertEqual(data, dummy_data_module_config.model_dump())
                elif fpath.endswith("model_config.json"):
                    self.assertEqual(data, dummy_model_config.to_dict())


@dataclass
class FlagResolutionCase:
    """One row of the use_templates / use_msa_server resolution matrix.

    ``yaml`` and ``cli`` use ``None`` to mean "not provided" (field absent from
    the runner yaml / flag omitted on the CLI), and ``True``/``False`` for an
    explicit value. ``expected`` is the value the runner should resolve to.
    """

    yaml: bool | None
    cli: bool | None
    expected: bool


# Resolution rule: the CLI arg wins when provided; otherwise the yaml value
# wins; otherwise the config default (True). The two cases marked "BUG #250"
# are the regressions this matrix guards against.
_FLAG_RESOLUTION_CASES = [
    pytest.param(
        FlagResolutionCase(yaml=None, cli=None, expected=True),
        id="yaml_unset+cli_omitted->default_on",
    ),
    pytest.param(
        FlagResolutionCase(yaml=None, cli=True, expected=True),
        id="yaml_unset+cli_true->on",
    ),
    pytest.param(
        FlagResolutionCase(yaml=None, cli=False, expected=False),
        id="yaml_unset+cli_false->off",
    ),
    pytest.param(
        FlagResolutionCase(yaml=True, cli=None, expected=True),
        id="yaml_true+cli_omitted->on",
    ),
    pytest.param(
        FlagResolutionCase(yaml=True, cli=True, expected=True),
        id="yaml_true+cli_true->on",
    ),
    pytest.param(
        FlagResolutionCase(yaml=True, cli=False, expected=False),
        id="yaml_true+cli_false->off(BUG#250)",
    ),
    pytest.param(
        FlagResolutionCase(yaml=False, cli=None, expected=False),
        id="yaml_false+cli_omitted->off(BUG#250)",
    ),
    pytest.param(
        FlagResolutionCase(yaml=False, cli=True, expected=True),
        id="yaml_false+cli_true->on",
    ),
    pytest.param(
        FlagResolutionCase(yaml=False, cli=False, expected=False),
        id="yaml_false+cli_false->off",
    ),
]


@pytest.fixture
def invoke_predict(tmp_path, monkeypatch, minimal_query_json):
    """Run `run_openfold predict` with the runner mocked.

    Returns the click result and the mocked runner class.
    """
    # predict also loads $OPENFOLD_CACHE/runner.yml
    monkeypatch.setenv("OPENFOLD_CACHE", str(tmp_path / "cache"))

    def invoke(runner_args: dict[str, Any] | None, args: Sequence[str]):
        cli_args = ["predict", "--query-json", str(minimal_query_json), *args]
        if runner_args is not None:
            runner_yaml_path = tmp_path / "runner.yml"
            runner_yaml_path.write_text(yaml.safe_dump(runner_args))
            cli_args += ["--runner-yaml", str(runner_yaml_path)]
        with patch(
            "openfold3.entry_points.experiment_runner.InferenceExperimentRunner"
        ) as mock_runner_class:
            result = CliRunner().invoke(run_openfold.cli, cli_args)
        return result, mock_runner_class

    return invoke


@pytest.fixture
def resolve_predict_config(invoke_predict, dummy_ckpt_file):
    """Run `run_openfold predict` with the runner mocked and return the resolved config.

    Going through the CLI checks the click defaults as well as the merge.
    """

    def resolve(
        runner_args: dict[str, Any] | None = None, args: Sequence[str] = ()
    ) -> InferenceExperimentConfig:
        result, mock_runner_class = invoke_predict(
            runner_args, ["--inference-ckpt-path", str(dummy_ckpt_file), *args]
        )
        assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
        return mock_runner_class.call_args.args[0]

    return resolve


class TestInferenceCommandLineSettings:
    @pytest.mark.parametrize("setting", ["use_templates", "use_msa_server"])
    @pytest.mark.parametrize("case", _FLAG_RESOLUTION_CASES)
    def test_cli_and_yaml_resolution(self, setting, case, resolve_predict_config):
        """CLI arg (when provided) overrides yaml; otherwise yaml/config default wins."""
        runner_args = None
        if case.yaml is not None:
            runner_args = {"experiment_settings": {setting: case.yaml}}
        args = []
        if case.cli is not None:
            args = [f"--{setting}", str(case.cli)]

        expt_config = resolve_predict_config(runner_args, args)

        assert getattr(expt_config.experiment_settings, setting) is case.expected

    @pytest.mark.parametrize("use_templates", [True, False])
    def test_use_templates_reaches_the_data_module_and_dataset(
        self, use_templates, resolve_predict_config, minimal_query_json
    ):
        """The data module (which prepares template inputs) and the dataset (which
        featurizes them) both follow the CLI flag."""
        expt_config = resolve_predict_config(
            args=["--use_templates", str(use_templates)]
        )
        runner = InferenceExperimentRunner(expt_config)
        runner.inference_query_set = InferenceQuerySet.from_json(minimal_query_json)

        data_module = runner.lightning_data_module

        assert data_module.use_templates is use_templates
        assert data_module.inference_config.use_templates is use_templates

    # The CLI arg wins when provided; otherwise the yaml value; otherwise the
    # predict default ("high").
    @pytest.mark.parametrize(
        ("yaml_value", "use_tf32", "expected"),
        [
            pytest.param(None, None, "high", id="yaml_unset+cli_omitted->high"),
            pytest.param(None, "True", "high", id="yaml_unset+cli_true->high"),
            pytest.param(None, "False", "highest", id="yaml_unset+cli_false->highest"),
            pytest.param(
                "highest", None, "highest", id="yaml_highest+cli_omitted->highest"
            ),
            pytest.param("highest", "True", "high", id="yaml_highest+cli_true->high"),
            pytest.param(
                "highest", "False", "highest", id="yaml_highest+cli_false->highest"
            ),
            pytest.param(
                "medium", None, "medium", id="yaml_medium+cli_omitted->medium"
            ),
            pytest.param("medium", "True", "high", id="yaml_medium+cli_true->high"),
            pytest.param(
                "medium", "False", "highest", id="yaml_medium+cli_false->highest"
            ),
        ],
    )
    def test_use_tf32_and_yaml_precision_resolution(
        self, yaml_value, use_tf32, expected, resolve_predict_config
    ):
        """``--use_tf32`` (when given) overrides the yaml precision."""
        runner_args = None
        if yaml_value is not None:
            runner_args = {"experiment_settings": {"fp32_matmul_precision": yaml_value}}
        args = [] if use_tf32 is None else ["--use_tf32", use_tf32]

        expt_config = resolve_predict_config(runner_args, args)

        assert expt_config.experiment_settings.fp32_matmul_precision == expected

    @pytest.mark.parametrize(
        "yaml_seeds",
        [
            pytest.param(None, id="unset"),
            pytest.param({"seeds": [7, 8]}, id="list"),
            pytest.param({"seeds": 7, "num_seeds": 2}, id="int"),
        ],
    )
    def test_num_model_seeds_replaces_yaml_seeds(
        self, yaml_seeds, resolve_predict_config
    ):
        runner_args = None
        if yaml_seeds is not None:
            runner_args = {"experiment_settings": yaml_seeds}

        expt_config = resolve_predict_config(runner_args, ["--num_model_seeds", "3"])

        # Generated from the start seed 42
        expected_seeds = [2746317213, 1181241943, 958682846]
        assert expt_config.experiment_settings.seeds == expected_seeds
        # Without an explicit data_seed, it follows the first model seed
        assert expt_config.data_module_args.data_seed == expected_seeds[0]

    def test_num_model_seeds_keeps_explicit_data_seed(self, resolve_predict_config):
        expt_config = resolve_predict_config(
            {"data_module_args": {"data_seed": 42}}, ["--num_model_seeds", "3"]
        )

        assert expt_config.data_module_args.data_seed == 42

    def test_num_diffusion_samples_merges_with_yaml_model_update(
        self, resolve_predict_config
    ):
        runner_args = {
            "model_update": {
                "custom": {"architecture": {"shared": {"num_recycles": 1}}}
            }
        }

        expt_config = resolve_predict_config(
            runner_args, ["--num_diffusion_samples", "17"]
        )

        assert expt_config.model_update.presets == ["predict"]
        shared = expt_config.model_update.custom["architecture"]["shared"]
        assert shared == {
            "num_recycles": 1,
            "diffusion": {"no_full_rollout_samples": 17},
        }

    def test_output_dir_overrides_yaml(self, tmp_path, resolve_predict_config):
        expt_config = resolve_predict_config(
            {"experiment_settings": {"output_dir": str(tmp_path / "from_yaml")}},
            ["--output-dir", str(tmp_path / "from_cli")],
        )

        assert expt_config.experiment_settings.output_dir == tmp_path / "from_cli"

    def test_ckpt_path_from_yaml(self, dummy_ckpt_file, invoke_predict):
        """With no checkpoint option, the runner yaml's path is used."""
        result, mock_runner_class = invoke_predict(
            {"inference_ckpt_path": str(dummy_ckpt_file)}, []
        )

        assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
        expt_config = mock_runner_class.call_args.args[0]
        assert expt_config.inference_ckpt_path == dummy_ckpt_file

    def test_ckpt_name_replaces_yaml_path(self, dummy_ckpt_file, invoke_predict):
        """`--inference-ckpt-name` overrides runner yaml's path."""
        result, _ = invoke_predict(
            {"inference_ckpt_path": str(dummy_ckpt_file)},
            ["--inference-ckpt-name", "not-a-checkpoint"],
        )

        assert result.exit_code != 0
        assert "not found in checkpoint registry" in str(result.exception)

    def test_ckpt_path_replaces_yaml_name(self, dummy_ckpt_file, invoke_predict):
        result, mock_runner_class = invoke_predict(
            {"inference_ckpt_name": "not-a-checkpoint"},
            ["--inference-ckpt-path", str(dummy_ckpt_file)],
        )

        assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
        expt_config = mock_runner_class.call_args.args[0]
        assert expt_config.inference_ckpt_path == dummy_ckpt_file
        assert expt_config.inference_ckpt_name is None

    def test_ckpt_path_and_name_options_exclusive(
        self, dummy_ckpt_file, invoke_predict
    ):
        result, _ = invoke_predict(
            None,
            [
                "--inference-ckpt-path",
                str(dummy_ckpt_file),
                "--inference-ckpt-name",
                "not-a-checkpoint",
            ],
        )

        assert result.exit_code != 0
        assert "not both" in str(result.exception)

    def test_default_runner_yaml_path_not_taken_from_yaml(
        self, tmp_path, resolve_predict_config
    ):
        """user_default_runner_yaml_path records the default runner yaml that
        was actually loaded. A value specified in the input runner yaml is not
        used and shouldn't be recorded in the config dump."""
        expt_config = resolve_predict_config(
            {"user_default_runner_yaml_path": str(tmp_path / "runner.yml")}
        )

        assert expt_config.user_default_runner_yaml_path is None

    def test_runner_places_intermediates_under_output_dir(
        self, tmp_path, dummy_ckpt_file
    ):
        """The runner points the MSA and template outputs at `output_dir`."""
        output_dir = tmp_path / "output"
        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            experiment_settings={
                "output_dir": output_dir,
                "use_templates": True,
            },
        )

        # The runner's constructor sets these paths in expt_config
        InferenceExperimentRunner(expt_config)

        msa_settings = expt_config.msa_computation_settings
        intermediate_root = output_dir / "openfold3_intermediates"
        assert msa_settings.saved_output_directory == (
            output_dir / "msas" / msa_settings.run_directory_name
        )
        assert msa_settings.workspace_directory.parent == (
            intermediate_root / "colabfold_msas"
        )
        template_settings = expt_config.template_preprocessor_settings
        assert template_settings.output_directory == (
            intermediate_root / "template_data" / msa_settings.run_directory_name
        )
        assert not intermediate_root.exists()

    def test_runner_preserves_explicit_template_output(self, tmp_path, dummy_ckpt_file):
        explicit_template_output = tmp_path / "template_data"
        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            experiment_settings={
                "output_dir": tmp_path / "output",
                "use_templates": True,
            },
            template_preprocessor_settings={
                "output_directory": explicit_template_output,
            },
        )

        runner = InferenceExperimentRunner(expt_config)

        template_settings = expt_config.template_preprocessor_settings
        assert template_settings.output_directory == explicit_template_output

        sentinel = explicit_template_output / "keep-me"
        sentinel.write_text("persistent")
        runner.cleanup_intermediates()
        assert sentinel.is_file()

    def test_predict_calls_cleanup_after_failure(
        self, minimal_query_json, dummy_ckpt_file
    ):
        with (
            patch(
                "openfold3.entry_points.experiment_runner.InferenceExperimentRunner"
            ) as mock_runner_class,
        ):
            mock_runner_class.return_value.run.side_effect = RuntimeError("failed")
            result = CliRunner().invoke(
                run_openfold.cli,
                [
                    "predict",
                    "--query-json",
                    str(minimal_query_json),
                    "--inference-ckpt-path",
                    str(dummy_ckpt_file),
                ],
            )

        assert result.exit_code != 0
        mock_runner_class.return_value.cleanup_intermediates.assert_called_once()

    def test_validator_import_does_not_create_tmp_intermediates(self, tmp_path):
        isolated_tmp = tmp_path / "tmp"
        isolated_tmp.mkdir()
        child_env = os.environ | {
            "TMPDIR": str(isolated_tmp),
            "TMP": str(isolated_tmp),
            "TEMP": str(isolated_tmp),
        }

        subprocess.run(
            [sys.executable, "-c", "import openfold3.entry_points.validator"],
            env=child_env,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )

        assert list(isolated_tmp.glob("of3-of-*")) == []

    @pytest.mark.parametrize("cleanup_enabled", [False, True])
    def test_cleanup_respects_template_cleanup_setting(
        self, tmp_path, dummy_ckpt_file, cleanup_enabled
    ):
        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            experiment_settings={
                "output_dir": tmp_path / "output",
                "use_msa_server": False,
                "use_templates": True,
            },
            msa_computation_settings={"cleanup_msa_dir": cleanup_enabled},
        )
        runner = InferenceExperimentRunner(expt_config)
        template_output = _reserve_template_output(expt_config)
        artifact = template_output / "artifact"
        artifact.write_text("temporary")

        runner.cleanup_intermediates()

        if cleanup_enabled:
            assert not template_output.exists()
        else:
            assert artifact.is_file()

    def test_template_directory_reservation_rejects_existing_path(
        self,
        tmp_path,
        dummy_ckpt_file,
    ):
        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            experiment_settings={
                "output_dir": tmp_path / "output",
                "use_templates": True,
            },
        )
        runner = InferenceExperimentRunner(expt_config)
        settings = expt_config.template_preprocessor_settings
        settings.output_directory.mkdir(parents=True)
        sentinel = settings.output_directory / "foreign-owner"
        sentinel.write_text("active")

        with pytest.raises(FileExistsError):
            settings.ensure_output_directories()

        runner.cleanup_intermediates()

        assert sentinel.read_text() == "active"

    @staticmethod
    def _invoke_align_msa_server(
        query_json: Path,
        output_dir: Path,
        extra_args: Sequence[str] = (),
        *,
        failure_stage: str | None = None,
    ):
        state: dict[str, Any] = {"workspaces": [], "template_configs": []}

        def fake_preprocess(inference_query_set, compute_settings, use_templates=True):
            state["msa_settings"] = compute_settings
            state["use_templates"] = use_templates
            state["workspaces"].append(compute_settings.workspace_directory)
            compute_settings.create_workspace()
            if failure_stage == "msa":
                raise RuntimeError("msa failed")
            saved_msa = compute_settings.saved_output_directory / "main/alignment.a3m"
            saved_msa.parent.mkdir(parents=True, exist_ok=True)
            saved_msa.write_text(">query\nTEST")
            inference_query_set.queries["query"].chains[0].main_msa_file_paths = [
                saved_msa
            ]
            return inference_query_set

        class FakeTemplatePreprocessor:
            def __init__(self, input_set, config):
                self.input_set = input_set
                self.config = config
                state["template_configs"].append(config)

            def __call__(self):
                if failure_stage == "template":
                    raise RuntimeError("template failed")
                cache_entry = self.config.cache_directory / "cached_template.npz"
                cache_entry.parent.mkdir(parents=True, exist_ok=True)
                cache_entry.write_bytes(b"npz")
                chain = self.input_set.queries["query"].chains[0]
                chain.template_alignment_file_path = cache_entry
                chain.template_entry_chain_ids = ["1abc_A"]

        with (
            patch(
                "openfold3.core.data.tools.colabfold_msa_server.preprocess_colabfold_msas",
                side_effect=fake_preprocess,
            ),
            patch(
                "openfold3.core.data.pipelines.preprocessing.template.TemplatePreprocessor",
                FakeTemplatePreprocessor,
            ),
        ):
            result = CliRunner().invoke(
                run_openfold.cli,
                [
                    "align-msa-server",
                    "--query-json",
                    str(query_json),
                    "--output-dir",
                    str(output_dir),
                    *extra_args,
                ],
            )
        return result, state

    @pytest.mark.parametrize("failure_stage", [None, "msa", "template"])
    def test_align_msa_server_always_cleans_its_workspace(
        self, tmp_path, minimal_query_json, failure_stage
    ):
        output_dir = tmp_path / "alignments"
        system_tmp = tmp_path / "system-tmp"
        system_tmp.mkdir()
        settings_yaml = tmp_path / "msa-settings.yml"
        settings_yaml.write_text(f"msa_output_directory: {output_dir}\n")

        with patch.object(tempfile, "gettempdir", return_value=str(system_tmp)):
            result, state = self._invoke_align_msa_server(
                minimal_query_json,
                output_dir,
                ["--msa-template-computation-settings-yaml", str(settings_yaml)],
                failure_stage=failure_stage,
            )

        assert result.exit_code == (0 if failure_stage is None else 1)
        assert state["use_templates"] is True
        assert state["workspaces"] and not state["workspaces"][0].exists()
        assert state["workspaces"][0].parent == (
            output_dir / "openfold3_intermediates" / "colabfold_msas"
        )
        assert not list(system_tmp.glob("of3-of-*"))
        if failure_stage != "msa":
            assert state["template_configs"][0].output_directory == (
                output_dir / "templates"
            )
        if failure_stage is None:
            saved_query = InferenceQuerySet.from_json(output_dir / "query_msa.json")
            for chain in saved_query.queries["query"].chains:
                assert all(path.exists() for path in chain.main_msa_file_paths)
                assert chain.template_alignment_file_path.exists()
                assert chain.template_entry_chain_ids == ["1abc_A"]

    def test_align_msa_server_no_use_templates(self, tmp_path, minimal_query_json):
        output_dir = tmp_path / "alignments"
        unused_template_dir = tmp_path / "should_not_exist"
        settings_yaml = tmp_path / "align-settings.yml"
        settings_yaml.write_text(
            yaml.safe_dump(
                {
                    "template_preprocessor_settings": {
                        "output_directory": str(unused_template_dir),
                    }
                }
            )
        )
        result, state = self._invoke_align_msa_server(
            minimal_query_json,
            output_dir,
            [
                "--no-use-templates",
                "--msa-computation-settings-yaml",
                str(settings_yaml),
            ],
        )

        assert result.exit_code == 0, result.output
        assert state["use_templates"] is False
        assert state["template_configs"] == []
        assert not (output_dir / "templates").exists()
        assert not unused_template_dir.exists()

    def test_align_msa_server_applies_settings_yaml(self, tmp_path, minimal_query_json):
        output_dir = tmp_path / "alignments"
        custom_template_dir = tmp_path / "custom_templates"
        settings_yaml = tmp_path / "align-settings.yml"
        settings_yaml.write_text(
            yaml.safe_dump(
                {
                    "msa_computation_settings": {
                        "msa_file_format": "a3m",
                        "server_user_agent": "custom-agent",
                    },
                    "template_preprocessor_settings": {
                        "max_templates": 7,
                        "fetch_missing_structures": False,
                        "output_directory": str(custom_template_dir),
                    },
                }
            )
        )

        result, state = self._invoke_align_msa_server(
            minimal_query_json,
            output_dir,
            ["--msa-template-computation-settings-yaml", str(settings_yaml)],
        )

        assert result.exit_code == 0, result.output
        assert state["msa_settings"].msa_file_format == "a3m"
        assert state["msa_settings"].server_user_agent == "custom-agent"
        assert state["template_configs"][0].max_templates == 7
        assert state["template_configs"][0].fetch_missing_structures is False
        assert state["template_configs"][0].output_directory == custom_template_dir

    def test_align_msa_server_rejects_train_template_mode(
        self, tmp_path, minimal_query_json
    ):
        settings_yaml = tmp_path / "train-mode.yml"
        settings_yaml.write_text(
            yaml.safe_dump({"template_preprocessor_settings": {"mode": "train"}})
        )

        result, _ = self._invoke_align_msa_server(
            minimal_query_json,
            tmp_path / "alignments",
            ["--msa-template-computation-settings-yaml", str(settings_yaml)],
        )

        assert result.exit_code != 0
        assert isinstance(result.exception, ValueError)

    def test_seeding_from_list(self, tmp_path, dummy_ckpt_file):
        test_yaml_str = textwrap.dedent("""\
            experiment_settings:
                seeds:
                  - 17
                  - 101
            """)
        test_yaml_file = tmp_path / "runner.yml"
        test_yaml_file.write_text(test_yaml_str)

        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            **config_utils.load_yaml(test_yaml_file),
        )
        assert expt_config.experiment_settings.seeds == [17, 101]

    def test_num_seeds_generates_from_starting_seed(self, dummy_ckpt_file):
        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            experiment_settings={"seeds": 7, "num_seeds": 3},
        )
        # Note that random.randint isn't actually guaranteed stable, so a new
        # Python version could break this, but that would also be a problem for
        # reproducibility in general, so we want to check it.
        expected_seeds = [647892279, 2795742288, 2301595691]
        assert expt_config.experiment_settings.seeds == expected_seeds

    @pytest.mark.parametrize(
        ("experiment_settings", "error"),
        [
            pytest.param(
                {"seeds": [7, 8], "num_seeds": 3}, "num_seeds", id="list_and_num_seeds"
            ),
            pytest.param({"num_seeds": 3}, "num_seeds", id="num_seeds_only"),
            pytest.param({"seeds": 7}, "num_seeds isn't set", id="int_only"),
        ],
    )
    def test_inconsistent_seed_settings_rejected(
        self, experiment_settings, error, dummy_ckpt_file
    ):
        with pytest.raises(ValidationError, match=error):
            InferenceExperimentConfig(
                inference_ckpt_path=dummy_ckpt_file,
                experiment_settings=experiment_settings,
            )

    @pytest.mark.parametrize(
        "data_seed, model_seed, expected_data_seed", [(114, 42, 114), (None, 123, 123)]
    )
    def test_synchronize_seeds_respects_data_seed(
        self,
        data_seed,
        model_seed,
        expected_data_seed,
        tmp_path,
        dummy_ckpt_file,
    ):
        test_yaml_str = textwrap.dedent(f"""\
            experiment_settings:
                seeds:
                  - {model_seed}
                  - 101
            """)

        if data_seed:
            test_yaml_str += textwrap.dedent(f"""\
                    data_module_args:
                        data_seed: {data_seed}
            """)

        test_yaml_file = tmp_path / "runner.yml"
        test_yaml_file.write_text(test_yaml_str)

        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            **config_utils.load_yaml(test_yaml_file),
        )
        assert expt_config.experiment_settings.seeds == [model_seed, 101]
        assert expt_config.data_module_args.data_seed == expected_data_seed


class TestTrainingCommandLineSettings:
    @staticmethod
    def _resolve_train_config(tmp_path, args):
        """Run `run_openfold train` with the runner mocked and return its config."""
        runner_args = {
            "experiment_settings": {"output_dir": str(tmp_path / "output")},
            "dataset_paths": {},
            "dataset_configs": {},
        }
        runner_yaml = tmp_path / "runner.yml"
        runner_yaml.write_text(yaml.safe_dump(runner_args))
        with patch(
            "openfold3.entry_points.experiment_runner.TrainingExperimentRunner"
        ) as mock_runner_class:
            result = CliRunner().invoke(
                run_openfold.cli,
                ["train", "--runner-yaml", str(runner_yaml), *args],
            )
        assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
        return mock_runner_class.call_args.args[0]

    def test_seed_sets_unset_data_seed(self, tmp_path):
        expt_config = self._resolve_train_config(tmp_path, ["--seed", "5"])
        assert expt_config.experiment_settings.seed == 5
        assert expt_config.data_module_args.data_seed == 5

    def test_all_overrides(self, tmp_path):
        expt_config = self._resolve_train_config(
            tmp_path, ["--seed", "5", "--data_seed", "6", "--use_tf32", "true"]
        )
        assert expt_config.experiment_settings.seed == 5
        assert expt_config.data_module_args.data_seed == 6
        assert expt_config.experiment_settings.fp32_matmul_precision == "high"


class TestInferenceCheckpointLoading:
    def test_inference_ckpt_path_respects_user_defined(self, dummy_ckpt_file):
        expt_config = InferenceExperimentConfig.model_validate(
            {"inference_ckpt_path": dummy_ckpt_file}
        )
        assert expt_config.inference_ckpt_path == dummy_ckpt_file

    def test_inference_ckpt_path_and_name_exclusive(self, dummy_ckpt_file):
        with pytest.raises(ValidationError, match="not both"):
            InferenceExperimentConfig.model_validate(
                {
                    "inference_ckpt_path": dummy_ckpt_file,
                    "inference_ckpt_name": DEFAULT_CHECKPOINT_NAME,
                }
            )

    def test_inference_ckpt_path_finds_default_ckpt_with_cache_name(self, tmp_path):
        expected_ckpt_path = (
            tmp_path
            / OPENFOLD_MODEL_CHECKPOINT_REGISTRY[DEFAULT_CHECKPOINT_NAME].file_name
        )
        # create a fake file with correct ckpt path using tmp_path as the cache dir
        _create_fake_file(expected_ckpt_path)

        # Try to find the chekcpoint path
        expt_config = InferenceExperimentConfig.model_validate({"cache_path": tmp_path})
        expected_ckpt_path = (
            tmp_path
            / OPENFOLD_MODEL_CHECKPOINT_REGISTRY[DEFAULT_CHECKPOINT_NAME].file_name
        )
        assert expt_config.inference_ckpt_name == DEFAULT_CHECKPOINT_NAME
        assert expt_config.inference_ckpt_path == expected_ckpt_path

    def test_inference_errors_when_default_not_found(self, tmp_path):
        # specify tmp_path to ensure clean cache directory
        # make a file path to old checkpoint to ensure error still raises when
        # old checkpoints are present
        legacy_checkpoint_name = "openfold3-p2-155k"
        legacy_ckpt_path = (
            tmp_path
            / OPENFOLD_MODEL_CHECKPOINT_REGISTRY[legacy_checkpoint_name].file_name
        )
        _create_fake_file(legacy_ckpt_path)

        with pytest.raises(ValueError, match="Default checkpoint .* not found"):
            InferenceExperimentConfig.model_validate({"cache_path": tmp_path})

    def test_loads_selected_ckpt_name(self, tmp_path, dummy_ckpt_file):
        # Introduce a dummy checkpoint into the registry to test if it can be selected
        dummy_ckpt_name = "dummy_ckpt"

        with (
            patch.dict(
                "openfold3.entry_points.parameters.OPENFOLD_MODEL_CHECKPOINT_REGISTRY",
                {
                    dummy_ckpt_name: CheckpointEntry(
                        file_name=dummy_ckpt_file.name, version_compatibility=">0.3.0"
                    )
                },
            ),
        ):
            expt_config = InferenceExperimentConfig.model_validate(
                {"cache_path": tmp_path, "inference_ckpt_name": dummy_ckpt_name}
            )

        expected_ckpt_path = dummy_ckpt_file
        assert expt_config.inference_ckpt_name == dummy_ckpt_name
        assert expt_config.inference_ckpt_path == expected_ckpt_path

    def test_load_legacy_ckpt_name_fails(self):
        legacy_ckpt_name = "openfold3-p2-155k"
        with pytest.raises(
            ValueError,
            match=f"Selected checkpoint {legacy_ckpt_name} is not compatible",
        ):
            InferenceExperimentConfig.model_validate(
                {"inference_ckpt_name": legacy_ckpt_name}
            )


class TestTemplatePreprocessorSettings:
    def test_overwrite_output_dir(self, tmp_path, dummy_ckpt_file):
        test_yaml_str = textwrap.dedent(f"""\
        template_preprocessor_settings:
            output_directory: {tmp_path / "custom_dir"}
        """)
        test_yaml_file = tmp_path / "runner.yml"
        test_yaml_file.write_text(test_yaml_str)
        expt_config = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            **config_utils.load_yaml(test_yaml_file),
        )

        assert expt_config.template_preprocessor_settings.output_directory == (
            tmp_path / "custom_dir"
        ), "Expected structure directory to match config file setting"


class TestRemoveQuerySetDuplicates:
    @pytest.fixture
    def dummy_output_path(self, tmp_path):
        # Creates the following directories:
        # <output_directory>
        #  ├── query_1
        # 	 └── seed_42
        #         ├── query_1_seed_42_sample_1_model.cif
        #         ├── query_1_seed_42_sample_2_model.cif
        # 	 └── seed_43
        #         ├── query_1_seed_43_sample_1_model.cif
        #         ├── query_1_seed_43_sample_2_model.cif
        #  ├── query_2
        # 	 └── seed_42
        #         ├── query_1_seed_42_sample_1_model.cif
        #         ├── query_1_seed_42_sample_2_model.cif
        # 	 └── seed_43
        #         ├── query_1_seed_43_sample_1_model.cif
        #         ├── <Missing sample 2>

        expected_fnames = [
            "query_1/seed_42/query_1_seed_42_sample_1_model.cif",
            "query_1/seed_42/query_1_seed_42_sample_2_model.cif",
            "query_1/seed_43/query_1_seed_43_sample_1_model.cif",
            "query_1/seed_43/query_1_seed_43_sample_2_model.cif",
            "query_2/seed_42/query_2_seed_42_sample_1_model.cif",
            "query_2/seed_42/query_2_seed_42_sample_2_model.cif",
            "query_2/seed_43/query_2_seed_43_sample_1_model.cif",
        ]

        for fname in expected_fnames:
            _create_fake_file(tmp_path / fname)

        return tmp_path

    def test_remove_duplicates(self, dummy_ckpt_file, dummy_output_path):
        input_query_set = InferenceQuerySet.model_validate(
            {
                "queries": {
                    "query_1": {
                        "chains": [
                            {
                                "molecule_type": "protein",
                                "chain_ids": ["A"],
                                "sequence": "TEST",
                            }
                        ]
                    },
                    "query_2": {
                        "chains": [
                            {
                                "molecule_type": "protein",
                                "chain_ids": ["A"],
                                "sequence": "TESTING",
                            }
                        ]
                    },
                    "query_3": {
                        "chains": [
                            {
                                "molecule_type": "protein",
                                "chain_ids": ["A"],
                                "sequence": "TESTTEST",
                            }
                        ]
                    },
                }
            }
        )

        experiment_config = InferenceExperimentConfig.model_validate(
            {
                "experiment_settings": {
                    "seeds": [42, 43],
                    "output_dir": dummy_output_path,
                },
                "inference_ckpt_path": dummy_ckpt_file,
                "model_update": {
                    "custom": {
                        "architecture": {
                            "shared": {"diffusion": {"no_full_rollout_samples": 2}}
                        }
                    }
                },
            }
        )
        expt_runner = InferenceExperimentRunner(experiment_config)

        deduplicated_set = expt_runner.remove_completed_queries_from_query_set(
            input_query_set
        )

        assert set(deduplicated_set.queries.keys()) == set(["query_2", "query_3"])
        # query_2 is partially completed: only its missing seed is re-predicted
        assert expt_runner.skip_datapoints == [("query_2", 42)]


class TestUserDefaultRunnerYaml:
    """Tests for the automatic loading of ``~/.openfold3/runner.yml``."""

    def test_no_default_runner_yaml(self, dummy_ckpt_file):
        """Scenario 1: no runner.yml in cache → defaults, path is None."""
        cfg = InferenceExperimentConfig(inference_ckpt_path=dummy_ckpt_file)

        assert cfg.user_default_runner_yaml_path is None
        assert cfg.output_writer_settings.structure_format == "cif"

    def test_default_runner_yaml_applied(self, tmp_path, dummy_ckpt_file):
        """Scenario 2: runner.yml in cache → settings applied, path recorded."""
        cache = tmp_path / ".openfold3"
        cache.mkdir()
        runner_yaml = cache / "runner.yml"
        runner_yaml.write_text(
            textwrap.dedent("""\
                output_writer_settings:
                    structure_format: pdb
                experiment_settings:
                    skip_existing: true
                data_module_args:
                    num_workers: 4
                """)
        )
        cfg = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            user_default_runner_yaml_path=runner_yaml.resolve(),
            **config_utils.load_yaml(runner_yaml),
        )

        assert cfg.user_default_runner_yaml_path == (cache / "runner.yml").resolve()
        assert cfg.output_writer_settings.structure_format == "pdb"
        assert cfg.experiment_settings.skip_existing is True
        assert cfg.data_module_args.num_workers == 4

    def test_explicit_runner_yaml_overrides_cache(self, tmp_path, dummy_ckpt_file):
        """Scenario 3: cache runner.yml + explicit override → merge, CLI wins."""
        cache = tmp_path / ".openfold3"
        cache.mkdir()
        runner_yaml = cache / "runner.yml"
        runner_yaml.write_text(
            textwrap.dedent("""\
                output_writer_settings:
                    structure_format: pdb
                experiment_settings:
                    skip_existing: true
                data_module_args:
                    num_workers: 4
                """)
        )
        override = tmp_path / "override.yml"
        override.write_text(
            textwrap.dedent("""\
                experiment_settings:
                    skip_existing: false
                data_module_args:
                    num_workers: 8
                """)
        )

        runner_args = config_utils.load_yaml(runner_yaml)
        config_utils.deep_update(runner_args, config_utils.load_yaml(override))

        cfg = InferenceExperimentConfig(
            inference_ckpt_path=dummy_ckpt_file,
            user_default_runner_yaml_path=runner_yaml.resolve(),
            **runner_args,
        )

        assert cfg.user_default_runner_yaml_path == (cache / "runner.yml").resolve()
        # inherited from cache default
        assert cfg.output_writer_settings.structure_format == "pdb"
        # overridden by explicit yaml
        assert cfg.experiment_settings.skip_existing is False
        assert cfg.data_module_args.num_workers == 8

    def test_corrupted_runner_yaml_raises_error(self, tmp_path, dummy_ckpt_file):
        """Scenario 4: cache runner.yml is corrupted → fails gracefully with yaml error."""
        import yaml

        cache = tmp_path / ".openfold3"
        cache.mkdir()

        runner_yaml = cache / "runner.yml"

        # Write an intentionally malformed YAML (indentation error)
        runner_yaml.write_text(
            textwrap.dedent("""\
                output_writer_settings:
                  structure_format: pdb
                 bad_indentation: true
                """)
        )

        # Verify that when attempting to build the configuration,
        # the system raises a YAML error, preventing silent failures.
        with pytest.raises(yaml.YAMLError):
            config_utils.load_yaml(runner_yaml)


class TestSetupOpenFold:
    @pytest.fixture(autouse=True)
    def _stub_ccd_freshness_check(self):
        """Keep these tests off the network and away from the installed CCD.

        ``setup_openfold.main`` calls ``setup_biotite_ccd`` with
        ``biotite.setup_ccd.OUTPUT_CCD``, resolved at import time -- so it is the
        real ~63 MB file in the environment, not anything under tmp_path, whatever
        HOME is patched to. Its staleness check does an unmocked ``head_object``
        against s3://openfold3-data, which makes these tests depend on that bucket
        being reachable and slow on a poor connection.

        Worse, ``download_s3_file`` is mocked here with a stub that only touches
        the path: were the check ever to report the CCD stale, the "download"
        would truncate the installed file to zero bytes and break every later test
        that needs it.

        Reporting the CCD as current skips the download entirely. No test in this
        class asserts on CCD behaviour; ``test_setup_openfold.py`` covers it
        directly against a tmp_path copy.
        """
        with patch("openfold3.setup_openfold.s3_file_matches_local", return_value=True):
            yield

    def test_non_interactive(self, tmp_path):
        env_patch = patch.dict(os.environ, {"HOME": str(tmp_path)}, clear=False)
        s3_patch = patch(
            "openfold3.setup_openfold.download_s3_file",
            side_effect=_fake_download_s3_file,
        )
        with env_patch, s3_patch:
            os.environ.pop("OPENFOLD_CACHE", None)
            result = CliRunner().invoke(setup_openfold.main, ["--non-interactive"])

        assert result.exit_code == 0, result.output
        expected_cache = tmp_path / ".openfold3"
        assert (expected_cache / CHECKPOINT_ROOT_FILENAME).exists()
        assert (expected_cache / CHECKPOINT_ROOT_FILENAME).read_text() == str(
            expected_cache
        )
        assert (
            expected_cache
            / OPENFOLD_MODEL_CHECKPOINT_REGISTRY[DEFAULT_CHECKPOINT_NAME].file_name
        ).exists()

    def test_existing_parameter_installation(self, tmp_path):
        # Pre-seed the checkpoint file and ckpt_root as if a prior install ran.
        existing_ckpt = (
            tmp_path
            / OPENFOLD_MODEL_CHECKPOINT_REGISTRY[DEFAULT_CHECKPOINT_NAME].file_name
        )
        pre_existing_content = "pre-existing dummy content"
        existing_ckpt.write_text(pre_existing_content)
        (tmp_path / CHECKPOINT_ROOT_FILENAME).write_text(str(tmp_path))

        # force_download_parameters defaults to False, so the existing file should
        # be left untouched.
        config = OpenFoldSetupConfig(
            openfold_cache=tmp_path,
            param_directory=tmp_path,
            selected_parameters="default",
            run_integration_tests=False,
        )
        config_file = tmp_path / "input_setup_config.json"
        config_file.write_text(config.model_dump_json())

        with patch(
            "openfold3.setup_openfold.download_s3_file",
            side_effect=_fake_download_s3_file,
        ):
            result = CliRunner().invoke(
                setup_openfold.main, ["--config", str(config_file)]
            )

        assert result.exit_code == 0, result.output
        assert (tmp_path / CHECKPOINT_ROOT_FILENAME).read_text() == str(tmp_path)
        # Content must be unchanged — download_model_parameters skips files that
        # already exist when force_download_parameters=False.
        assert existing_ckpt.read_text() == pre_existing_content

    def test_fresh_parameter_default_download(self, tmp_path):
        config = OpenFoldSetupConfig(
            openfold_cache=tmp_path,
            param_directory=tmp_path,
            selected_parameters="default",
            run_integration_tests=False,
        )
        config_file = tmp_path / "input_setup_config.json"
        config_file.write_text(config.model_dump_json())

        with patch(
            "openfold3.setup_openfold.download_s3_file",
            side_effect=_fake_download_s3_file,
        ):
            result = CliRunner().invoke(
                setup_openfold.main, ["--config", str(config_file)]
            )

        assert result.exit_code == 0, result.output
        assert (tmp_path / CHECKPOINT_ROOT_FILENAME).exists()
        assert (tmp_path / CHECKPOINT_ROOT_FILENAME).read_text() == str(tmp_path)
        assert (
            tmp_path
            / OPENFOLD_MODEL_CHECKPOINT_REGISTRY[DEFAULT_CHECKPOINT_NAME].file_name
        ).exists()

    def test_fresh_parameter_download_all(self, tmp_path):
        config = OpenFoldSetupConfig(
            openfold_cache=tmp_path,
            param_directory=tmp_path,
            selected_parameters="all",
            run_integration_tests=False,
        )
        config_file = tmp_path / "input_setup_config.json"
        config_file.write_text(config.model_dump_json())

        with patch(
            "openfold3.setup_openfold.download_s3_file",
            side_effect=_fake_download_s3_file,
        ):
            result = CliRunner().invoke(
                setup_openfold.main, ["--config", str(config_file)]
            )

        assert result.exit_code == 0, result.output
        assert (tmp_path / CHECKPOINT_ROOT_FILENAME).exists()
        assert (tmp_path / CHECKPOINT_ROOT_FILENAME).read_text() == str(tmp_path)

        expected_checkpoints = list(
            set(OPENFOLD_MODEL_CHECKPOINT_REGISTRY.keys()) - set(LEGACY_CHECKPOINTS)
        )
        for ckpt_name in expected_checkpoints:
            assert (
                tmp_path / OPENFOLD_MODEL_CHECKPOINT_REGISTRY[ckpt_name].file_name
            ).exists()


def test_skip_random_init_context_manager():
    original_func = initialization.trunc_normal_init_

    with skip_random_init():
        # function should be noop
        assert initialization.trunc_normal_init_ is not original_func
        assert initialization.trunc_normal_init_.__name__ == "noop_init"

    # function should be restored
    assert initialization.trunc_normal_init_ is original_func
