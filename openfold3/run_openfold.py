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

r"""

Main run script for OpenFold3. Please see the README for usage details.

"""

# ruff: noqa: F821

import logging
import os
from pathlib import Path
from typing import Any

import click

from openfold3.core.config import config_utils
from openfold3.entry_points.import_utils import _configure_torch_backend
from openfold3.entry_points.parameters import DEFAULT_CACHE_PATH

logger = logging.getLogger(__name__)

# Starting seed that `--num-model-seeds` generates its seeds from
NUM_MODEL_SEEDS_START_SEED = 42

_USE_TF32_HELP = (
    "Shortcut for experiment_settings.fp32_matmul_precision: true sets 'high'"
    " (TF32 or an equivalent), false sets 'highest'. If unset, the value from the"
    " runner yaml (or the default) is used."
)


def _override(runner_args: dict[str, Any], path: str, value: object) -> None:
    """Set the runner setting at the dotted `path` to a command line value.

    `None` means the option wasn't given and it is not added. Overrides are
    merged before the config is validated, so they're validated and recorded
    like any other setting.
    """
    if value is None:
        return
    *parents, leaf = path.split(".")
    update: dict[str, Any] = {leaf: value}
    for key in reversed(parents):
        update = {key: update}
    config_utils.deep_update(runner_args, update)


def _fp32_matmul_precision(use_tf32: bool | None) -> str | None:
    """The `fp32_matmul_precision` that `--use_tf32` stands for."""
    if use_tf32 is None:
        return None
    return "high" if use_tf32 else "highest"


@click.group()
def cli():
    pass


@cli.command()
@click.option(
    "--runner-yaml",
    "--runner_yaml",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    required=True,
    help="Yaml that specifies model and dataset parameters,"
    " see examples/training_new.yml",
)
@click.option("--seed", type=int, help="Initial seed for all processes")
@click.option(
    "--data-seed",
    "--data_seed",
    type=int,
    help="Initial seed for data pipeline. Defaults to seed if not specified.",
)
@click.option(
    "--use_tf32",
    type=bool,
    default=None,
    help=_USE_TF32_HELP + " The default for training is 'highest'.",
)
def train(
    runner_yaml: Path,
    seed: int | None = None,
    data_seed: int | None = None,
    use_tf32: bool | None = None,
):
    """Perform a training experiment with a preprepared dataset cache."""
    _configure_torch_backend()

    from openfold3.entry_points.experiment_runner import (
        TrainingExperimentRunner,
    )
    from openfold3.entry_points.validator import (
        TrainingExperimentConfig,
    )

    runner_dict = config_utils.load_yaml(runner_yaml)
    _override(runner_dict, "experiment_settings.seed", seed)
    _override(runner_dict, "data_module_args.data_seed", data_seed)
    _override(
        runner_dict,
        "experiment_settings.fp32_matmul_precision",
        _fp32_matmul_precision(use_tf32),
    )

    expt_config = TrainingExperimentConfig.model_validate(runner_dict)

    expt_runner = TrainingExperimentRunner(expt_config)
    expt_runner.setup()
    expt_runner.run()


@cli.command()
@click.option(
    "--query-json",
    "--query_json",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    required=True,
    help="Json containing the queries for prediction.",
)
@click.option(
    "--inference-ckpt-path",
    "--inference_ckpt_path",
    type=click.Path(exists=True, file_okay=True, dir_okay=True, path_type=Path),
    required=False,
    help="Path for model checkpoint to be used for inference. Replaces the"
    " checkpoint path and name from the runner yaml. Mutually exclusive with"
    " --inference-ckpt-name. If neither is set, uses the default checkpoint"
    " name downloaded to $OPENFOLD_CACHE [default: ~/.openfold3/]",
)
@click.option(
    "--inference-ckpt-name",
    "--inference_ckpt_name",
    type=str,
    required=False,
    help="Name of the checkpoint to be used for inference. Replaces the"
    " checkpoint path and name from the runner yaml. Mutually exclusive with"
    " --inference-ckpt-path. If neither is set, uses the default checkpoint"
    " name downloaded to $OPENFOLD_CACHE [default: ~/.openfold3/]",
)
@click.option(
    "--num-diffusion-samples",
    "--num_diffusion_samples",
    type=click.IntRange(min=1),
    default=None,
    required=False,
    help=(
        "Number of diffusion samples to generate for each query. Shortcut for"
        " model_update.custom.architecture.shared.diffusion.no_full_rollout_samples."
    ),
)
@click.option(
    "--num-model-seeds",
    "--num_model_seeds",
    type=click.IntRange(min=1),
    default=None,
    required=False,
    help=(
        "Number of model seeds to use for each query, generated from a fixed"
        " starting seed. Replaces the seeds from the runner yaml: shortcut for"
        f" setting experiment_settings.seeds to {NUM_MODEL_SEEDS_START_SEED} and"
        " experiment_settings.num_seeds. To generate seeds from another"
        " starting seed, set both in the runner yaml."
    ),
)
@click.option(
    "--runner-yaml",
    "--runner_yaml",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    required=False,
    help="Yaml that specifies model and dataset parameters, see examples/runner.yml",
)
@click.option(
    "--use-msa-server",
    "--use_msa_server",
    type=bool,
    default=None,
    help=(
        "Use ColabFold MSA server to perform alignments. If unset, the value from"
        " the runner yaml (or config default) is used."
    ),
)
@click.option(
    "--use-templates",
    "--use_templates",
    type=bool,
    default=None,
    help=(
        "Whether to use templates for prediction. If unset, the value from the"
        " runner yaml (or config default) is used."
    ),
)
@click.option(
    "--output-dir",
    "--output_dir",
    type=click.Path(exists=False, file_okay=True, dir_okay=True, path_type=Path),
    required=False,
    help="Output directory for writing results",
)
@click.option(
    "--cluster-environment",
    "--cluster_environment",
    type=click.Choice(["auto", "slurm", "local", "mpi"]),
    default=None,
    help=(
        "How distributed ranks are launched. 'auto' (default): SLURM manages"
        " the ranks only if launched with srun, otherwise OpenFold3 starts them"
        " itself. 'local': always start them locally. 'slurm': always let SLURM"
        " manage them (launch with srun). 'mpi': use MPI. If unset, the value"
        " from the runner yaml (or the default) is used."
    ),
)
@click.option(
    "--use_tf32",
    type=bool,
    default=None,
    help=_USE_TF32_HELP + " The default for prediction is 'high'.",
)
def predict(
    query_json: Path,
    inference_ckpt_path: Path | None = None,
    inference_ckpt_name: str | None = None,
    num_diffusion_samples: int | None = None,
    num_model_seeds: int | None = None,
    runner_yaml: Path | None = None,
    use_msa_server: bool | None = None,
    use_templates: bool | None = None,
    output_dir: Path | None = None,
    cluster_environment: str | None = None,
    use_tf32: bool | None = None,
):
    """Perform inference on a set of queries defined in the query_json."""
    _configure_torch_backend()

    from openfold3.entry_points.experiment_runner import (
        InferenceExperimentRunner,
    )
    from openfold3.entry_points.validator import (
        InferenceExperimentConfig,
    )
    from openfold3.projects.of3_all_atom.config.inference_query_format import (
        InferenceQuerySet,
    )

    logging.basicConfig(level=logging.INFO)

    default_yml = (
        Path(os.environ.get("OPENFOLD_CACHE") or DEFAULT_CACHE_PATH) / "runner.yml"
    )
    user_default_runner_path = None

    if default_yml.exists():
        runner_args = config_utils.load_yaml(default_yml)
        user_default_runner_path = default_yml.resolve()
    else:
        runner_args = dict()

    if runner_yaml:
        config_utils.deep_update(runner_args, config_utils.load_yaml(runner_yaml))

    runner_args["user_default_runner_yaml_path"] = user_default_runner_path

    # The path and name select the checkpoint together, so either option
    # replaces both settings from the runner yaml. Pydantic model validation
    # handles validation of the checkpoint path and name combination.
    if inference_ckpt_path is not None or inference_ckpt_name is not None:
        runner_args.pop("inference_ckpt_path", None)
        runner_args.pop("inference_ckpt_name", None)
    _override(runner_args, "inference_ckpt_path", inference_ckpt_path)
    _override(runner_args, "inference_ckpt_name", inference_ckpt_name)
    _override(runner_args, "experiment_settings.output_dir", output_dir)
    _override(runner_args, "experiment_settings.use_msa_server", use_msa_server)
    _override(runner_args, "experiment_settings.use_templates", use_templates)
    _override(
        runner_args,
        "model_update.custom.architecture.shared.diffusion.no_full_rollout_samples",
        num_diffusion_samples,
    )
    # Like the checkpoint options, this replaces both seed settings.
    if num_model_seeds is not None:
        _override(runner_args, "experiment_settings.seeds", NUM_MODEL_SEEDS_START_SEED)
        _override(runner_args, "experiment_settings.num_seeds", num_model_seeds)
    _override(runner_args, "pl_trainer_args.cluster_environment", cluster_environment)
    _override(
        runner_args,
        "experiment_settings.fp32_matmul_precision",
        _fp32_matmul_precision(use_tf32),
    )

    expt_config = InferenceExperimentConfig.model_validate(runner_args)
    expt_runner = InferenceExperimentRunner(expt_config)

    # Load inference query set
    query_set = InferenceQuerySet.from_json(query_json)

    # Run the forward pass
    try:
        expt_runner.setup()
        expt_runner.run(query_set)
    except BaseException:
        expt_runner.cleanup_intermediates()
        raise
    expt_runner.cleanup()


@cli.command()
@click.option(
    "--query-json",
    "--query_json",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    required=True,
    help="Json containing the queries for prediction.",
)
@click.option(
    "--output-dir",
    "--output_dir",
    type=click.Path(exists=False, file_okay=False, dir_okay=True, path_type=Path),
    required=True,
    help="Output directory for writing alignments and templates",
)
@click.option(
    "--msa-template-computation-settings-yaml",
    "--msa_template_computation_settings_yaml",
    "--msa-computation-settings-yaml",
    "--msa_computation_settings_yaml",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    required=False,
    help="Yaml file to customize ColabFold MSA and template preprocessing settings."
    " Accepts msa_computation_settings and template_preprocessor_settings sections"
    " (or a flat MsaComputationSettings yaml).",
)
@click.option(
    "--use-templates/--no-use-templates",
    "--use_templates/--no_use_templates",
    default=True,
    help="Whether to fetch and preprocess templates after MSA alignment.",
)
def align_msa_server(
    query_json: Path,
    output_dir: Path,
    msa_template_computation_settings_yaml: Path | None = None,
    use_templates: bool = True,
):
    """Generate ColabFold alignments and templates without running model inference.

    Submit all queries for the job in one JSON file. The command writes a new
    ``query_msa.json`` whose alignment and template paths point to files in
    ``output_dir``. Server and template settings can be supplied with
    ``msa_template_computation_settings_yaml``.
    """
    from openfold3.core.data.pipelines.preprocessing.template_inference import (
        prepare_inference_template_inputs,
    )
    from openfold3.projects.of3_all_atom.config.dataset_config_components import (
        InferenceTemplateSettings,
    )
    from openfold3.core.data.tools.colabfold_msa_server import (
        preprocess_colabfold_msas,
    )
    from openfold3.entry_points.validator import AlignMsaServerConfig
    from openfold3.projects.of3_all_atom.config.inference_query_format import (
        InferenceQuerySet,
    )

    logging.basicConfig(level=logging.INFO)

    raw_config = (
        config_utils.load_yaml(msa_template_computation_settings_yaml)
        if msa_template_computation_settings_yaml
        else None
    )
    config = AlignMsaServerConfig.from_config_dict(
        raw_config, output_dir, use_templates=use_templates
    )
    msa_settings = config.msa_computation_settings
    msa_settings._set_workspace_root(
        output_dir / "openfold3_intermediates" / "colabfold_msas"
    )
    try:
        query_set = InferenceQuerySet.from_json(query_json)
        query_set = preprocess_colabfold_msas(
            inference_query_set=query_set,
            compute_settings=msa_settings,
            use_templates=use_templates,
        )
        if use_templates:
            logger.info("Running template preprocessing...")
            prepare_inference_template_inputs(
                query_set=query_set,
                template=InferenceTemplateSettings(),
                tps=config.template_preprocessor_settings,
            )
            logger.info("Template preprocessing complete!")

        with open(output_dir / "query_msa.json", "w") as fp:
            fp.write(query_set.model_dump_json(indent=4))
    finally:
        try:
            msa_settings.cleanup_workspace()
        except OSError:
            logger.warning(
                "Could not remove temporary MSA workspace for run %s",
                msa_settings.run_directory_name,
                exc_info=True,
            )


if __name__ == "__main__":
    cli()
