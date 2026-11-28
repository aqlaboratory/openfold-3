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

"""Tests for the template selection settings (the `template` config section) and the
example configs that set them."""

import copy
import dataclasses
import datetime
import sqlite3
import warnings
from pathlib import Path

import pytest
from pydantic import ValidationError

from openfold3.core.config import config_utils
from openfold3.core.data.pipelines.preprocessing.template import (
    TemplatePreprocessorSettings,
)
from openfold3.core.data.pipelines.sample_processing.template_candidates import (
    check_single_template_structure_mode,
    template_structure_mode,
)
from openfold3.core.data.primitives.sequence.template_hit_filter import (
    TemplateHitFilterSettings,
)
from openfold3.entry_points.validator import (
    InferenceExperimentConfig,
    TrainingExperimentConfig,
)
from openfold3.projects.of3_all_atom.config.dataset_config_components import (
    TemplateFilterConfig,
)
from openfold3.projects.of3_all_atom.config.dataset_configs import (
    TrainingDatasetSpec,
)

EXAMPLES_DIR = Path(__file__).parents[2] / "examples"
TRAINING_YAMLS = sorted((EXAMPLES_DIR / "training_yamls").glob("*.yml"))
FULL_CONFIG = EXAMPLES_DIR / "reference_full_config" / "full_config.yml"


class TestDefaults:
    def test_filter_defaults(self):
        assert TemplateFilterConfig().model_dump() == {
            "max_subsequence_ratio": 0.95,
            "min_hit_length": 10,
            "min_resolved_fraction": 0.10,
            "min_align_ratio": 0.1,
        }


class TestRuntimeSettingsParity:
    """The filter config section and the runtime settings built from it stay in
    sync."""

    def test_same_field_names(self):
        assert set(TemplateFilterConfig.model_fields) == {
            f.name for f in dataclasses.fields(TemplateHitFilterSettings)
        }

    def test_same_defaults(self):
        assert (
            TemplateHitFilterSettings(**TemplateFilterConfig().model_dump())
            == TemplateHitFilterSettings()
        )


class TestBoundsAndUnknownKeys:
    def test_unknown_filter_key_is_rejected(self):
        with pytest.raises(ValidationError, match="extra_forbidden"):
            TemplateFilterConfig.model_validate({"min_len": 10})


class TestTemplatePreprocessorSettingsFields:
    def test_npz_structure_format_is_an_error(self, tmp_path):
        with pytest.raises(NotImplementedError, match="structure_file_format npz"):
            TemplatePreprocessorSettings(
                output_directory=tmp_path, structure_file_format="npz"
            )


# ---------------------------------------------------------------------------
# Example configs
# ---------------------------------------------------------------------------

#: Values of path keys that are not paths
_NOT_PATHS = {"none", "null", "last", "hpc", "registry"}


def _is_path_key(key: str) -> bool:
    return key.endswith(("_path", "_directory", "_file", "_dir"))


def _stand_in(key: str, value: str, root: Path) -> Path:
    """An existing stand-in of the right kind for a path of an example config.

    The file name is kept, so suffix checks (e.g. a CCD SQLite) still apply.
    """
    root.mkdir(parents=True)
    target = root / (Path(value).name or "path")
    if key.endswith(("_directory", "_dir")) or key == "cache_path":
        target.mkdir()
    elif key.endswith("_db_path") or key.endswith("metadata_path"):
        sqlite3.connect(target).close()
    else:
        target.touch()
    return target


def _with_stand_in_paths(data, tmp_path: Path):
    """A copy of a config with every path replaced by an existing stand-in, since
    file and directory fields check that their path exists."""
    count = 0

    def rewrite(node):
        nonlocal count
        if isinstance(node, list):
            return [rewrite(item) for item in node]
        if not isinstance(node, dict):
            return node
        out = {}
        for key, value in node.items():
            if (
                isinstance(value, str)
                and value.strip().lower() not in _NOT_PATHS
                and (_is_path_key(key) or value.startswith("/shared/"))
            ):
                count += 1
                out[key] = str(_stand_in(key, value, tmp_path / f"p{count}"))
            else:
                out[key] = rewrite(value)
        return out

    return rewrite(copy.deepcopy(data))


def _training_dataset_specs(config: TrainingExperimentConfig, data: dict) -> list:
    """The dataset specs of a training config, as the experiment runner builds them."""
    specs = []
    for mode, datasets in copy.deepcopy(data["dataset_configs"]).items():
        for name, spec in datasets.items():
            spec["name"] = name
            spec["mode"] = mode
            spec.setdefault("config", {})["dataset_paths"] = config.dataset_paths[name]
            specs.append(TrainingDatasetSpec.model_validate(spec))
    return specs


class TestExampleConfigs:
    """The example configs load, with their paths replaced by existing stand-ins."""

    @pytest.mark.parametrize("path", TRAINING_YAMLS, ids=lambda p: p.stem)
    def test_training_yaml_loads(self, path, tmp_path):
        data = _with_stand_in_paths(config_utils.load_yaml(path), tmp_path)
        settings = data.get("experiment_settings", {})
        wandb_config = data.get("logging_config", {}).get("wandb_config")
        if settings.get("preemption_safe_resume") and wandb_config["id"] is None:
            # a placeholder the user fills, like the project and entity names
            wandb_config["id"] = "run-id"

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            config = TrainingExperimentConfig.model_validate(data)
            specs = _training_dataset_specs(config, data)

        check_single_template_structure_mode([spec.config for spec in specs])
        for spec in specs:
            mode = template_structure_mode(spec.config.dataset_paths)
            assert (mode is not None) == (spec.dataset_class != "RNAMonomerDataset"), (
                spec.name
            )

    def test_full_config_loads(self, tmp_path):
        data = _with_stand_in_paths(config_utils.load_yaml(FULL_CONFIG), tmp_path)

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            config = InferenceExperimentConfig.model_validate(data)

        assert config.dataset_config_kwargs.template.max_release_date == (
            datetime.date(2021, 9, 30)
        )
