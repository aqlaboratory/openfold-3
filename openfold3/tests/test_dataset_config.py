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

import datetime
import textwrap
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest
from pydantic import ValidationError

from openfold3.core.config import config_utils
from openfold3.core.data.framework.data_module import (
    DataModule,
    DataModuleConfig,
    InferenceDataModule,
)
from openfold3.core.data.pipelines.preprocessing.template import (
    TemplatePreprocessorSettings,
)
from openfold3.core.data.tools.colabfold_msa_server import MsaComputationSettings
from openfold3.projects.of3_all_atom.config.dataset_config_components import (
    InferenceTemplateSettings,
)
from openfold3.projects.of3_all_atom.config.dataset_configs import (
    DATASET_CONFIG_REGISTRY,
    TEMPLATE_ALIGNMENT_FILENAMES,
    InferenceDatasetConfigKwargs,
    InferenceDatasetSpec,
    InferenceJobConfig,
    TrainingDatasetPaths,
    TrainingDatasetSpec,
    WeightedPDBConfig,
)
from openfold3.projects.of3_all_atom.config.inference_query_format import (
    InferenceQuerySet,
)


def test_register_dataset_config_returns_decorated_class():
    assert isinstance(WeightedPDBConfig, type)
    assert DATASET_CONFIG_REGISTRY.get("WeightedPDBDataset") is WeightedPDBConfig


class TestOF3DatasetConfigConstruction:
    def test_load_pdb_weighted_config(self, tmp_path):
        template_files = _template_files(tmp_path)
        test_dummy_file = tmp_path / "test.json"
        test_dummy_file.write_text("test")
        test_yaml_str = textwrap.dedent(f"""\
            name: dataset1
            mode: train
            dataset_class: WeightedPDBDataset
            weight: 0.37
            config:
                crop:
                    token_crop:
                        token_budget: 10
                        crop_weights:
                            contiguous: 0.33
                            spatial: 0.33
                            spatial_interface: 0.33
                    chain_crop:
                        enabled: true
                        n_chains: 7
                        interface_distance_threshold: 12.5
                        ligand_inclusion_distance: 4.5
                dataset_paths:
                    alignments_directory: None
                    alignment_array_directory: {tmp_path}
                    dataset_cache_file: {test_dummy_file}
                    target_structure_file_format: npz
                    target_structures_directory: {tmp_path}
                    reference_molecule_directory: {tmp_path}
                    template_alignment_db_path: {template_files["store"]}
                    template_metadata_path: {template_files["index"]}
                    template_structures_directory: {tmp_path} 
                    template_file_format: cif
                    ccd_file: {template_files["ccd"]}
        """)
        test_yaml_file = tmp_path / "runner.yml"
        test_yaml_file.write_text(test_yaml_str)

        input_dict = config_utils.load_yaml(test_yaml_file)
        actual_config = TrainingDatasetSpec.model_validate(input_dict)
        expected_fields = {
            "name": "dataset1",
            "mode": "train",
            "dataset_class": "WeightedPDBDataset",
            "weight": 0.37,
            "config": {
                "crop": {
                    # based on yaml specified settings
                    "token_crop": {
                        "enabled": True,
                        "token_budget": 10,
                        "crop_weights": {
                            "contiguous": 0.33,
                            "spatial": 0.33,
                            "spatial_interface": 0.33,
                        },
                    },
                    "chain_crop": {
                        "enabled": True,
                        "n_chains": 7,
                        "interface_distance_threshold": 12.5,
                        "ligand_inclusion_distance": 4.5,
                    },
                },
                # based on default dataset settings
                "sample_weights": {
                    "a_prot": 3.0,
                    "a_nuc": 3.0,
                    "a_ligand": 1.0,
                    "w_chain": 0.5,
                    "w_interface": 1.0,
                },
                "dataset_paths": {
                    "alignments_directory": None,
                    "dataset_cache_file": test_dummy_file,
                    "alignment_array_directory": tmp_path,
                    "target_structures_directory": tmp_path,
                    "target_structure_file_format": "npz",
                    "reference_molecule_directory": tmp_path,
                    "template_alignment_db_path": template_files["store"],
                    "template_metadata_path": template_files["index"],
                    "template_structures_directory": tmp_path,
                    "template_file_format": "cif",
                    "ccd_file": template_files["ccd"],
                },
            },
        }
        expected_dataset_config = TrainingDatasetSpec.model_validate(expected_fields)
        assert expected_dataset_config == actual_config

    def test_load_protein_monomer_dataset_config(self, tmp_path):
        template_files = _template_files(tmp_path)
        test_dummy_file = tmp_path / "test.json"
        test_dummy_file.write_text("test")
        test_yaml_str = textwrap.dedent(f"""\
            name: dataset1
            mode: train
            dataset_class: ProteinMonomerDataset
            weight: 0.5
            config:
                dataset_paths:
                    alignments_directory: none
                    alignment_array_directory: {tmp_path}
                    dataset_cache_file: {test_dummy_file}
                    target_structure_file_format: npz
                    target_structures_directory: {tmp_path}
                    reference_molecule_directory: {tmp_path}
                    template_alignment_db_path: {template_files["store"]}
                    template_metadata_path: {template_files["index"]}
                    template_structures_directory: {tmp_path} 
                    template_file_format: cif
                    ccd_file: {template_files["ccd"]}
        """)
        test_yaml_file = tmp_path / "runner.yml"
        test_yaml_file.write_text(test_yaml_str)
        input_dict = config_utils.load_yaml(test_yaml_file)
        actual_config = TrainingDatasetSpec.model_validate(input_dict)

        expected_fields = {
            "name": "dataset1",
            "mode": "train",
            "dataset_class": "ProteinMonomerDataset",
            "weight": 0.5,
            "config": {
                # Verify that custom loss weights for protein monomer are supported
                "loss": {
                    "loss_weights": {
                        "bond": 0.0,
                        "mse": 4.0,
                        "experimentally_resolved": 0.0,
                        "plddt": 0.0,
                        "pae": 0.0,
                        "pde": 0.0,
                    },
                },
                "dataset_paths": {
                    "alignment_array_directory": tmp_path,
                    "dataset_cache_file": test_dummy_file,
                    "target_structures_directory": tmp_path,
                    "target_structure_file_format": "npz",
                    "reference_molecule_directory": tmp_path,
                    "template_alignment_db_path": template_files["store"],
                    "template_metadata_path": template_files["index"],
                    "template_structures_directory": tmp_path,
                    "template_file_format": "cif",
                    "ccd_file": template_files["ccd"],
                },
            },
        }
        expected_config = TrainingDatasetSpec.model_validate(expected_fields)
        assert expected_config == actual_config

    def test_load_disordered_pdb_dataset_config(self, tmp_path):
        template_files = _template_files(tmp_path)
        test_dummy_file = tmp_path / "test.json"
        test_dummy_file.write_text("test")
        test_yaml_str = textwrap.dedent(f"""\
            name: dataset1
            mode: train
            dataset_class: DisorderedPDBDataset
            weight: 0.02
            config:
                dataset_paths:
                    alignments_directory: none
                    alignment_array_directory: {tmp_path}
                    dataset_cache_file: {test_dummy_file}
                    target_structure_file_format: npz
                    target_structures_directory: {tmp_path}
                    reference_molecule_directory: {tmp_path}
                    template_alignment_db_path: {template_files["store"]}
                    template_metadata_path: {template_files["index"]}
                    template_structure_array_directory: {tmp_path} 
                    template_file_format: npz
                    ccd_file: None
        """)
        test_yaml_file = tmp_path / "runner.yml"
        test_yaml_file.write_text(test_yaml_str)
        input_dict = config_utils.load_yaml(test_yaml_file)
        actual_config = TrainingDatasetSpec.model_validate(input_dict)

        expected_fields = {
            "name": "dataset1",
            "mode": "train",
            "dataset_class": "DisorderedPDBDataset",
            "weight": 0.02,
            "config": {
                "disable_non_protein_diffusion_weights": True,
                "dataset_paths": {
                    "alignment_array_directory": tmp_path,
                    "dataset_cache_file": test_dummy_file,
                    "target_structures_directory": tmp_path,
                    "target_structure_file_format": "npz",
                    "reference_molecule_directory": tmp_path,
                    "template_alignment_db_path": template_files["store"],
                    "template_metadata_path": template_files["index"],
                    "template_structure_array_directory": tmp_path,
                    "template_file_format": "npz",
                    "ccd_file": None,
                },
                "loss": {
                    "loss_weights": {
                        "bond": 0.0,
                        "mse": 4.0,
                        "experimentally_resolved": 0.0,
                        "plddt": 0.0,
                        "pae": 0.0,
                        "pde": 0.0,
                    },
                },
            },
        }
        expected_config = TrainingDatasetSpec.model_validate(expected_fields)
        assert expected_config == actual_config

    def test_error_if_no_alignment_path_set(self, tmp_path):
        test_dummy_file = tmp_path / "test.json"
        test_dummy_file.write_text("test")
        with pytest.raises(ValueError, match="Exactly one"):
            TrainingDatasetPaths.model_validate(
                {
                    "alignments_directory": None,
                    "alignment_db_directory": None,
                    "alignment_array_directory": None,
                    "dataset_cache_file": test_dummy_file,
                    "target_structures_directory": tmp_path,
                    "target_structure_file_format": "npz",
                    "reference_molecule_directory": tmp_path,
                }
            )

    def test_error_if_two_alignment_paths_set(self, tmp_path):
        test_dummy_file = tmp_path / "test.json"
        test_dummy_file.write_text("test")
        with pytest.raises(ValueError, match="Exactly one"):
            TrainingDatasetPaths.model_validate(
                {
                    "alignments_directory": tmp_path,
                    "alignment_db_directory": tmp_path,
                    "alignment_array_directory": None,
                    "dataset_cache_file": test_dummy_file,
                    "target_structures_directory": tmp_path,
                    "target_structure_file_format": "npz",
                    "reference_molecule_directory": tmp_path,
                }
            )

    def test_dataset_config_with_no_template_paths(self, tmp_path):
        """Test that dataset configs work when template paths are None."""
        test_dummy_file = tmp_path / "test.json"
        test_dummy_file.write_text("test")

        with pytest.warns(UserWarning, match="No template paths provided"):
            config = TrainingDatasetPaths.model_validate(
                {
                    "alignments_directory": None,
                    "alignment_array_directory": tmp_path,
                    "dataset_cache_file": test_dummy_file,
                    "target_structures_directory": tmp_path,
                    "target_structure_file_format": "npz",
                    "reference_molecule_directory": tmp_path,
                    "template_structures_directory": None,
                    "template_structure_array_directory": None,
                    "template_file_format": None,
                }
            )

        assert config.template_structures_directory is None
        assert config.template_structure_array_directory is None

    def test_error_if_both_template_paths_set(self, tmp_path):
        test_dummy_file = tmp_path / "test.json"
        test_dummy_file.write_text("test")
        with pytest.raises(ValueError, match="Only one template path"):
            TrainingDatasetPaths.model_validate(
                {
                    "alignments_directory": None,
                    "alignment_array_directory": tmp_path,
                    "dataset_cache_file": test_dummy_file,
                    "target_structures_directory": tmp_path,
                    "target_structure_file_format": "npz",
                    "reference_molecule_directory": tmp_path,
                    "template_structures_directory": tmp_path,
                    "template_structure_array_directory": tmp_path,
                    "template_file_format": "cif",
                }
            )

    def test_error_if_invalid_template_file_format_for_structures_directory(
        self, tmp_path
    ):
        test_dummy_file = tmp_path / "test.json"
        test_dummy_file.write_text("test")
        with pytest.raises(
            ValueError, match="template_file_format must be one of: cif, pdb"
        ):
            TrainingDatasetPaths.model_validate(
                {
                    "alignments_directory": None,
                    "alignment_array_directory": tmp_path,
                    "dataset_cache_file": test_dummy_file,
                    "target_structures_directory": tmp_path,
                    "target_structure_file_format": "npz",
                    "reference_molecule_directory": tmp_path,
                    "template_structures_directory": tmp_path,
                    "template_structure_array_directory": None,
                    "template_file_format": "pkl",
                    **_template_inputs(tmp_path),
                }
            )

    def test_error_if_invalid_template_file_format_for_array_directory(self, tmp_path):
        test_dummy_file = tmp_path / "test.json"
        test_dummy_file.write_text("test")
        with pytest.raises(
            ValueError, match="template_file_format must be one of: pkl, npz"
        ):
            TrainingDatasetPaths.model_validate(
                {
                    "alignments_directory": None,
                    "alignment_array_directory": tmp_path,
                    "dataset_cache_file": test_dummy_file,
                    "target_structures_directory": tmp_path,
                    "target_structure_file_format": "npz",
                    "reference_molecule_directory": tmp_path,
                    "template_structures_directory": None,
                    "template_structure_array_directory": tmp_path,
                    "template_file_format": "cif",
                    **_template_inputs(tmp_path),
                }
            )


class TestInferenceConfigConstruction:
    def test_inference_config_loading(self, tmp_path):
        inference_set = InferenceQuerySet.model_validate(
            {
                "queries": {
                    "query_1": {
                        "use_msas": False,
                        "chains": [
                            {
                                "molecule_type": "protein",
                                "chain_ids": "A",
                                "sequence": "PVLSCGEWQCL",
                                "main_msa_file_paths": None,
                                "paired_msa_file_paths": None,
                            },
                            {
                                "molecule_type": "ligand",
                                "chain_ids": ["F", "G", "H"],
                                "ccd_codes": "ATP",
                            },
                            {
                                "molecule_type": "ligand",
                                "chain_ids": "Z",
                                "smiles": "CC(=O)OC1C[NH+]2CCC1CC2",
                            },
                        ],
                    },
                },
            }
        )

        inference_config = InferenceJobConfig(
            query_set=inference_set,
            template_preprocessor_settings=TemplatePreprocessorSettings(),
        )
        inference_spec = InferenceDatasetSpec(config=inference_config)
        dataset_specs = [inference_spec]

        data_config = DataModuleConfig(
            datasets=dataset_specs,
            batch_size=1,
            epoch_len=1,
            num_epochs=1,
        )

        data_module = InferenceDataModule(
            data_config,
            use_msa_server=False,
            use_templates=False,
            msa_computation_settings=MsaComputationSettings(),
        )
        assert data_module.prepare_data_per_node is False

        data_module.prepare_data()
        data_module.setup()

        dataloader = data_module.predict_dataloader()

        # Option: Test feature generation once create_features is written
        # Would require a real msa file
        assert len(dataloader) == 1
        it = iter(dataloader)
        next(it)  # this is currently causing a segfault in Py3.13

    def test_setup_broadcasts_query_and_template_settings(self):
        rank_zero_query_set = object()
        rank_zero_template_settings = object()
        data_module = object.__new__(InferenceDataModule)
        data_module.use_templates = True
        data_module.inference_config = SimpleNamespace(
            query_set=object(),
            template_preprocessor_settings=object(),
        )

        def broadcast_rank_zero_state(state, src):
            assert src == 0
            state[:] = [rank_zero_query_set, rank_zero_template_settings]

        with (
            patch.object(
                InferenceDataModule,
                "world_size",
                new_callable=PropertyMock,
                return_value=2,
            ),
            patch(
                "openfold3.core.data.framework.data_module.dist.get_rank",
                return_value=1,
            ),
            patch(
                "openfold3.core.data.framework.data_module.dist.broadcast_object_list",
                side_effect=broadcast_rank_zero_state,
            ),
            patch("openfold3.core.data.framework.data_module.DataModule.setup"),
        ):
            data_module.setup()

        assert data_module.inference_config.query_set is rank_zero_query_set
        assert (
            data_module.inference_config.template_preprocessor_settings
            is rank_zero_template_settings
        )


def _template_files(tmp_path) -> dict:
    """Template input files of a dataset (empty files, as only paths are checked)."""
    files = {
        "store": tmp_path / "pdb_full.sqlite",
        "index": tmp_path / "template_metadata.sqlite",
        "ccd": tmp_path / "components.sqlite",
    }
    for path in files.values():
        path.touch()
    return files


def _template_inputs(tmp_path) -> dict:
    """The alignment source and metadata index of a dataset with templates."""
    files = _template_files(tmp_path)
    return {
        "template_alignment_db_path": files["store"],
        "template_metadata_path": files["index"],
    }


def _dataset_paths(tmp_path, **template_paths) -> dict:
    cache_file = tmp_path / "cache.json"
    cache_file.write_text("{}")
    return {
        "alignments_directory": None,
        "alignment_array_directory": tmp_path,
        "dataset_cache_file": cache_file,
        "target_structures_directory": tmp_path,
        "target_structure_file_format": "npz",
        "reference_molecule_directory": tmp_path,
        **template_paths,
    }


def _validate_dataset_config(dataset_class: str, tmp_path, **config):
    config.setdefault("dataset_paths", _dataset_paths(tmp_path))
    return DATASET_CONFIG_REGISTRY.get(dataset_class).model_validate(
        {"name": "dataset", **config}
    )


_CUTOFF_2021 = datetime.date(2021, 9, 30)
_INFERENCE_CHAIN_CACHE_BYTES = 512 * 2**20


@pytest.mark.filterwarnings("ignore:No template paths provided")
class TestTemplateDatasetDefaults:
    @pytest.mark.parametrize(
        "dataset_class, take_top_k, max_release_date, min_release_date_diff_days",
        [
            ("WeightedPDBDataset", False, None, 60),
            ("DisorderedPDBDataset", False, None, 60),
            ("ValidationPDBDataset", True, _CUTOFF_2021, None),
            ("ProteinMonomerDataset", False, datetime.date(2018, 4, 30), None),
            ("RNAMonomerDataset", False, None, None),
        ],
    )
    def test_partial_update_keeps_dataset_defaults(
        self,
        tmp_path,
        dataset_class,
        take_top_k,
        max_release_date,
        min_release_date_diff_days,
    ):
        template = _validate_dataset_config(
            dataset_class, tmp_path, template={"filter": {"min_hit_length": 8}}
        ).template

        assert template.take_top_k is take_top_k
        assert template.max_release_date == max_release_date
        assert template.min_release_date_diff_days == min_release_date_diff_days
        assert template.n_templates == 4
        assert template.max_hits == 20
        assert template.filter.min_hit_length == 8
        assert template.filter.max_subsequence_ratio == 0.95
        assert template.filter.min_resolved_fraction == 0.10
        assert template.cache.template_chain_cache_max_bytes == 0

    def test_explicit_null_turns_a_default_cutoff_off(self, tmp_path):
        template = _validate_dataset_config(
            "ValidationPDBDataset", tmp_path, template={"max_release_date": None}
        ).template

        assert template.max_release_date is None


class TestTemplateInferenceDefaults:
    def test_partial_template_update_keeps_inference_defaults(self):
        template = InferenceDatasetConfigKwargs.model_validate(
            {"template": {"filter": {"min_hit_length": 8}}}
        ).template

        assert template.take_top_k is True
        assert template.max_release_date is None
        assert (
            template.cache.template_chain_cache_max_bytes
            == _INFERENCE_CHAIN_CACHE_BYTES
        )
        assert template.n_templates == 4
        assert template.filter.min_hit_length == 8
        assert template.filter.max_subsequence_ratio == 0.95

    @pytest.mark.parametrize(
        "config_class", [InferenceDatasetConfigKwargs, InferenceTemplateSettings]
    )
    def test_release_date_diff_is_rejected_at_inference(self, config_class):
        """Inference queries have no release date, so the setting cannot apply.

        The settings class itself rejects it, so every config section that declares
        it does too.
        """
        data = {"min_release_date_diff_days": 60}
        if config_class is not InferenceTemplateSettings:
            data = {"template": data}

        with pytest.raises(ValidationError, match="min_release_date_diff_days"):
            config_class.model_validate(data)


@pytest.mark.filterwarnings("ignore:No template paths provided")
class TestTemplateDatasetPaths:
    def test_template_alignment_file_order(self):
        assert TEMPLATE_ALIGNMENT_FILENAMES == (
            "hmm_output.sto.zst",
            "hmm_output.sto",
            "hmm_output.a3m.zst",
            "hmm_output.a3m",
        )

    def test_one_alignment_source(self, tmp_path):
        store = tmp_path / "pdb_full.sqlite"
        store.touch()

        with pytest.raises(ValidationError, match="not both"):
            TrainingDatasetPaths.model_validate(
                _dataset_paths(
                    tmp_path,
                    template_alignment_db_path=str(store),
                    template_alignment_directory=str(tmp_path),
                )
            )


@pytest.mark.filterwarnings("ignore:No template paths provided")
class TestTemplatePathRules:
    @pytest.mark.parametrize("value", ["{tmp}", None], ids=str)
    def test_template_cache_directory_is_an_error(self, tmp_path, value):
        cache_directory = value.format(tmp=tmp_path) if value else value

        with pytest.raises(ValidationError, match="template_cache_directory"):
            TrainingDatasetPaths.model_validate(
                _dataset_paths(tmp_path, template_cache_directory=cache_directory)
            )

    @pytest.mark.parametrize("given", [("store",), ("index", "arrays")], ids="+".join)
    def test_incomplete_template_paths_are_an_error(self, tmp_path, given):
        files = _template_files(tmp_path)
        template_paths = {
            "store": {"template_alignment_db_path": files["store"]},
            "index": {"template_metadata_path": files["index"]},
            "arrays": {
                "template_structure_array_directory": tmp_path,
                "template_file_format": "npz",
            },
        }

        with pytest.raises(ValidationError, match="Incomplete template paths"):
            TrainingDatasetPaths.model_validate(
                _dataset_paths(
                    tmp_path,
                    **{k: v for name in given for k, v in template_paths[name].items()},
                )
            )

    def _cif_paths(self, tmp_path) -> dict:
        return _dataset_paths(
            tmp_path,
            **_template_inputs(tmp_path),
            template_structures_directory=tmp_path,
            template_file_format="cif",
            ccd_file=_template_files(tmp_path)["ccd"],
        )

    def test_raw_template_structures_must_be_mmcif(self, tmp_path):
        with pytest.raises(ValidationError, match="must be mmCIF files"):
            TrainingDatasetPaths.model_validate(
                {**self._cif_paths(tmp_path), "template_file_format": "pdb"}
            )

    def test_datasets_in_different_structure_modes_are_an_error(self, tmp_path):
        arrays_paths = _dataset_paths(
            tmp_path,
            **_template_inputs(tmp_path),
            template_structure_array_directory=tmp_path,
            template_file_format="npz",
        )
        cif_paths = self._cif_paths(tmp_path)
        data_config = DataModuleConfig(
            datasets=[
                TrainingDatasetSpec(
                    name=name,
                    dataset_class="WeightedPDBDataset",
                    mode="train",
                    weight=0.5,
                    config={"dataset_paths": paths},
                )
                for name, paths in (("arrays", arrays_paths), ("cifs", cif_paths))
            ],
            batch_size=1,
            epoch_len=1,
            num_epochs=1,
        )

        with pytest.raises(ValueError, match="arrays: arrays; cif: cifs"):
            DataModule(data_config)
