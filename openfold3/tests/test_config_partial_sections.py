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

"""Every config field can be set in a runner yaml without changing any other.

When part of the config is overridden (e.g. `model_update: {custom: ...}`),
Pydantic combines it with the field type's defaults. A field whose default is an
instance with different values (e.g. `ModelUpdate(presets=["predict"])`) loses
that default whenever any of its fields is set via an override dict (e.g. coming
from our config yamls). For each leaf field (not a PyDantic model), these tests
set it explicitly to its default value using a nested override dict with only
that field (plus required fields with no default value), then check that the
whole resolved config is unchanged.

We set to the default instead of a different value because:

1. We can compare directly with the original default instance without having to
   separately modify that one field on it.
2. We don't have to know about the specific allowed values for each field.
3. Some after validators actually *do* modify other fields when one field is
   modified, which is intentional, and we would have to special case these.

This test covers the core behavior of "can we pass in an override for just one
field without affecting others". These tests wouldn't catch if PyDantic dropped
the value we passed it, but at that point we're just testing that setting a
field with a dict actually sets the field, which is core PyDantic functionality.

Note that we deliberately distinguish here between fields that are PyDantic
models and those that are collections like dicts or lists. Overrides of any part
of these replace the entire collection rather than merging with its defaults.
Otherwise, it would be impossible to remove elements from a collection using an
override dict.
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from openfold3.entry_points.validator import (
    InferenceExperimentConfig,
    TrainingExperimentConfig,
)
from openfold3.projects.of3_all_atom.config.dataset_configs import (
    DATASET_CONFIG_REGISTRY,
    TrainingDatasetSpec,
)


def _leaf_fields(
    model: BaseModel, prefix: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Path and value of every field that isn't itself a pydantic model."""
    for name in type(model).model_fields:
        value = getattr(model, name)
        if isinstance(value, BaseModel):
            yield from _leaf_fields(value, (*prefix, name))
        else:
            yield (*prefix, name), value


def _merge(base: dict[str, Any], path: tuple[str, ...], value: Any) -> dict[str, Any]:
    """Copy of `base` with `value` set at `path`."""
    key, *rest = path
    merged = dict(base)
    merged[key] = _merge(base.get(key, {}), tuple(rest), value) if rest else value
    return merged


def _assert_each_leaf_settable_alone(
    build: Callable[[dict[str, Any]], BaseModel], required: dict[str, Any]
) -> None:
    default = build(required)
    expected = default.model_dump(mode="json")
    changed = {}
    for path, value in _leaf_fields(default):
        resolved = build(_merge(required, path, value)).model_dump(mode="json")
        if resolved != expected:
            changed[".".join(path)] = [
                k for k in expected if resolved[k] != expected[k]
            ]
    assert not changed, f"Setting these fields alone changed other fields: {changed}"


def test_inference_config_fields_settable_alone(tmp_path: Path) -> None:
    ckpt = tmp_path / "dummy.ckpt"
    ckpt.write_text("dummy")
    _assert_each_leaf_settable_alone(
        InferenceExperimentConfig.model_validate,
        {
            "inference_ckpt_path": ckpt,
            "cache_path": tmp_path / "cache",
            "experiment_settings": {"output_dir": tmp_path / "output"},
        },
    )


def test_training_config_fields_settable_alone(tmp_path: Path) -> None:
    _assert_each_leaf_settable_alone(
        TrainingExperimentConfig.model_validate,
        {
            "dataset_paths": {},
            "dataset_configs": {},
            "experiment_settings": {"output_dir": tmp_path / "output"},
        },
    )


@pytest.mark.parametrize("dataset_class", sorted(DATASET_CONFIG_REGISTRY._registry))
def test_dataset_config_fields_settable_alone(
    dataset_class: str, tmp_path: Path
) -> None:
    cache_file = tmp_path / "cache.json"
    cache_file.write_text("{}")
    dataset_paths = {
        "alignments_directory": tmp_path,
        "dataset_cache_file": cache_file,
        "target_structures_directory": tmp_path,
        "target_structure_file_format": "npz",
        "reference_molecule_directory": tmp_path,
        # No template paths: templates need an alignment source, a metadata index and
        # a structure directory together, and these checks are about the config
    }

    def build(config: dict[str, Any]) -> BaseModel:
        spec = TrainingDatasetSpec.model_validate(
            {
                "name": "dataset",
                "mode": "train",
                "dataset_class": dataset_class,
                "config": config,
            }
        )
        return spec.config

    _assert_each_leaf_settable_alone(build, {"dataset_paths": dataset_paths})
