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

"""Tests for the template input checks of query chains, TemplatePreprocessorSettings
and TemplateStructurePreprocessor."""

import getpass
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from openfold3.core.data.pipelines.preprocessing.template import (
    TemplatePreprocessorSettings,
    TemplateStructurePreprocessor,
)
from openfold3.entry_points.validator import InferenceExperimentConfig
from openfold3.projects.of3_all_atom.config.inference_query_format import Chain

# ---------------------------------------------------------------------------
# Template inputs of a query chain
# ---------------------------------------------------------------------------


def _chain(**fields) -> Chain:
    return Chain(molecule_type="protein", chain_ids=["A"], sequence="ACDEF", **fields)


@pytest.mark.parametrize(
    "fields, match",
    [
        pytest.param(
            dict(template_alignment_file_path="{aln}", template_cif_paths=["{cif}"]),
            "Cannot specify both",
            id="both_aln_and_cif_paths",
        ),
        pytest.param(
            dict(template_cif_chain_ids=["A"]),
            "can only be specified when 'template_cif_paths'",
            id="chain_ids_without_cif_paths",
        ),
        pytest.param(
            dict(template_cif_paths=["{cif}"], template_cif_chain_ids=["A", "B"]),
            "Length mismatch",
            id="chain_ids_length_mismatch",
        ),
        pytest.param(
            dict(
                template_cif_paths=["{cif}", "{cif}"],
                template_cif_chain_ids=["A", None],
            ),
            "null entries are not allowed",
            id="mixed_chain_ids",
        ),
    ],
)
def test_chain_template_inputs_invalid(tmp_path, fields, match):
    aln, cif = tmp_path / "a.sto", tmp_path / "t.cif"
    aln.touch()
    cif.touch()

    def fill(value):
        if isinstance(value, list):
            return [fill(v) for v in value]
        return value.format(aln=aln, cif=cif) if isinstance(value, str) else value

    with pytest.raises(ValueError, match=match):
        _chain(**{k: fill(v) for k, v in fields.items()})


@pytest.mark.parametrize("named", [False, True], ids=["unnamed", "named"])
def test_chain_takes_any_number_of_template_cifs(tmp_path, named):
    cif = tmp_path / "t.cif"
    cif.touch()
    chain = _chain(
        template_cif_paths=[cif] * 6,
        **(dict(template_cif_chain_ids=["A"] * 6) if named else {}),
    )
    assert len(chain.template_cif_paths) == 6


@pytest.mark.parametrize("value", [None, ["1abc_A"]])
def test_chain_template_entry_chain_ids_ignored_with_warning(value):
    with pytest.warns(FutureWarning, match="'template_entry_chain_ids' is ignored"):
        chain = _chain(template_entry_chain_ids=value)
    assert "template_entry_chain_ids" not in chain.model_dump()


# ---------------------------------------------------------------------------
# Removed TemplatePreprocessorSettings fields
# ---------------------------------------------------------------------------

#: The template_preprocessor_settings block of the reference full config before the
#: removal (examples/reference_full_config/full_config.yml)
OLD_REFERENCE_SETTINGS = {
    "mode": "predict",
    "moltypes": [0],
    "max_sequences_parse": 200,
    "max_seq_id": None,
    "min_align": None,
    "min_len": None,
    "max_release_date": None,
    "min_release_date_diff": None,
    "max_templates": 20,
    "cif_direct_min_score": 0.1,
    "min_f_resolved": 0.1,
    "fetch_missing_structures": True,
    "create_precache": False,
    "preparse_structures": False,
    "create_logs": False,
    "n_processes": 1,
    "chunksize": 1,
    "preprocess_timeout": 60,
    "structure_directory": None,
    "structure_file_format": "cif",
    "output_directory": None,
    "precache_directory": None,
    "structure_array_directory": None,
    "cache_directory": None,
    "log_directory": None,
    "ccd_file_path": None,
    "template_alignment_directory": None,
    "alignment_representatives_fasta": None,
}

#: Where each removed setting lives now, as named in the error (None: no replacement)
NEW_LOCATIONS = {
    "max_seq_id": "template.filter.max_subsequence_ratio",
    "min_align": "template.filter.min_align_ratio",
    "min_len": "template.filter.min_hit_length",
    "min_f_resolved": "template.filter.min_resolved_fraction",
    "max_templates": "template.max_hits",
    "min_release_date_diff": "template.min_release_date_diff_days",
    "max_release_date": "template.max_release_date",
    "mode": None,
    "create_logs": None,
    "log_directory": None,
    "max_sequences_parse": None,
    "create_precache": None,
    "precache_directory": None,
    "cache_directory": None,
    "template_alignment_directory": None,
    "alignment_representatives_fasta": None,
}


def _inference_config(tmp_path: Path, settings: dict) -> InferenceExperimentConfig:
    ckpt = tmp_path / "dummy.ckpt"
    ckpt.write_text("dummy content")
    # Raw settings, validated like user input
    return InferenceExperimentConfig.model_validate(
        {
            "inference_ckpt_path": ckpt,
            "cache_path": tmp_path / "cache",
            "template_preprocessor_settings": settings,
        }
    )


def _assert_names_new_location(message: str, name: str) -> None:
    location = NEW_LOCATIONS[name]
    if location is None:
        assert f"{name} (removed, no replacement)" in message
    else:
        assert f"{name} -> set {location}" in message


def test_removed_fields_give_one_error_listing_all(tmp_path):
    """The old reference settings (many removed keys set to null) fail with one error
    naming every removed key."""
    with pytest.raises(ValueError) as error:
        _inference_config(tmp_path, OLD_REFERENCE_SETTINGS)

    message = str(error.value)
    assert message.count("contains removed fields") == 1
    for name in NEW_LOCATIONS:
        _assert_names_new_location(message, name)
    assert "dataset_config_kwargs.template.max_release_date" in message


# ---------------------------------------------------------------------------
# Template output directories
# ---------------------------------------------------------------------------


def test_settings_derives_default_directories(tmp_path):
    with patch(
        "openfold3.core.data.tools.utils.tempfile.gettempdir",
        return_value=str(tmp_path),
    ):
        settings = TemplatePreprocessorSettings()

    output_directory = tmp_path / f"of3-of-{getpass.getuser()}" / "template_data"

    assert settings.output_directory == output_directory
    assert settings.structure_directory == output_directory / "template_structures"
    # Structure arrays are a user input
    assert settings.preparse_structures
    assert settings.structure_array_directory is None
    assert not output_directory.exists()


def test_template_directories_are_created_when_preparation_starts(tmp_path):
    output_directory = tmp_path / "template_data"
    settings = TemplatePreprocessorSettings()
    settings._set_inference_output_directory(output_directory)

    assert settings.structure_directory == output_directory / "template_structures"
    assert settings.structure_array_directory is None
    assert not output_directory.exists()

    settings.ensure_output_directories()

    assert output_directory.is_dir()
    assert settings._run_owned_output_directory == output_directory


def test_inference_replaces_only_implicit_template_paths(tmp_path):
    explicit_structures = tmp_path / "my_structures"
    settings = TemplatePreprocessorSettings(structure_directory=explicit_structures)
    output_directory = tmp_path / "output" / "template_data"

    settings._set_inference_output_directory(output_directory)

    assert settings.output_directory == output_directory
    assert settings.structure_directory == explicit_structures
    assert explicit_structures.is_dir()
    assert not output_directory.exists()


def test_template_structure_preprocessor_needs_an_array_directory(tmp_path):
    structure_directory = tmp_path / "structures"
    structure_directory.mkdir()
    (structure_directory / "1abc.cif").write_text("data_1abc\n")
    settings = TemplatePreprocessorSettings(
        output_directory=tmp_path / "out", structure_directory=structure_directory
    )

    with pytest.raises(RuntimeError, match="structure_array_directory is required"):
        TemplateStructurePreprocessor(settings)()


def test_template_structure_preprocessor_writes_arrays(tmp_path):
    """The array directory is created when the preprocessor is called."""
    structure_directory = tmp_path / "structures"
    structure_directory.mkdir()
    shutil.copy(
        Path(__file__).parents[4] / "test_data" / "mmcifs" / "1ubq.cif",
        structure_directory / "1ubq.cif",
    )
    with patch(
        "openfold3.core.data.tools.utils.tempfile.gettempdir",
        return_value=str(tmp_path / "tmp"),
    ):
        settings = TemplatePreprocessorSettings(
            structure_directory=structure_directory,
            structure_array_directory=tmp_path / "structure_arrays",
        )

    preprocessor = TemplateStructurePreprocessor(settings)
    assert preprocessor.template_entry_ids == ["1ubq"]
    assert not (tmp_path / "structure_arrays").exists()
    preprocessor()

    arrays = tmp_path / "structure_arrays" / "1ubq"
    assert sorted(p.name for p in arrays.iterdir()) == [
        "1ubq_A.npz",
        "chain_id_to_moltype.npz",
    ]
