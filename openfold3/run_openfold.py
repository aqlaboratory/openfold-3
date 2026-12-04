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

_USE_TF32_HELP = (
    "Shortcut for experiment_settings.fp32_matmul_precision: true sets 'high'"
    " (TF32 or an equivalent), false sets 'highest'. If unset, the value from the"
    " runner yaml (or the default) is used."
)


def _apply_use_tf32(runner_args: dict[str, Any], use_tf32: bool | None) -> None:
    """Merge the ``--use_tf32`` override, if given, into ``runner_args``."""
    if use_tf32 is None:
        return
    precision = "high" if use_tf32 else "highest"
    config_utils.deep_update(
        runner_args, {"experiment_settings": {"fp32_matmul_precision": precision}}
    )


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

    # overwrite seed defaults if provided:
    if seed is not None:
        runner_dict["experiment_settings"]["seed"] = seed

    if data_seed is not None:
        runner_dict["data_module_args"]["data_seed"] = data_seed

    _apply_use_tf32(runner_dict, use_tf32)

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
    help="Path for model checkpoint to be used for inference. "
    "If not specified, will attempt to find or download parameters to "
    "$OPENFOLD_CACHE [default: ~/.openfold3/]",
)
@click.option(
    "--inference-ckpt-name",
    "--inference_ckpt_name",
    type=str,
    required=False,
    help="Name of the checkpoint to be used for inference."
    " Only used if `inference_ckpt_path` is not specified.",
)
@click.option(
    "--num-diffusion-samples",
    "--num_diffusion_samples",
    type=int,
    default=None,
    required=False,
    help="Number of diffusion samples to generate for each query.",
)
@click.option(
    "--num-model-seeds",
    "--num_model_seeds",
    type=int,
    default=None,
    required=False,
    help="Number of model seeds to use for each query.",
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

    if cluster_environment is not None:
        config_utils.deep_update(
            runner_args,
            {"pl_trainer_args": {"cluster_environment": cluster_environment}},
        )

    _apply_use_tf32(runner_args, use_tf32)

    expt_config = InferenceExperimentConfig(
        inference_ckpt_path=inference_ckpt_path,
        inference_ckpt_name=inference_ckpt_name,
        user_default_runner_yaml_path=user_default_runner_path,
        **runner_args,
    )
    expt_runner = InferenceExperimentRunner(
        expt_config,
        num_diffusion_samples,
        num_model_seeds,
        use_msa_server,
        use_templates,
        output_dir,
    )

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
    help="Output directory for writing alignments",
)
@click.option(
    "--msa-computation-settings-yaml",
    "--msa_computation_settings_yaml",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    required=False,
    help="Yaml file to customize Colabfold MSA settings,"
    " see MsaComputationSettings for options.",
)
def align_msa_server(
    query_json: Path,
    output_dir: Path,
    msa_computation_settings_yaml: Path | None = None,
):
    """Generate ColabFold alignments without running model inference.

    Submit all queries for the job in one JSON file. The command writes a new
    ``query_msa.json`` whose alignment paths point to files in ``output_dir``.
    Server settings can be supplied with ``msa_computation_settings_yaml``.
    """
    from openfold3.core.data.tools.colabfold_msa_server import (
        MsaComputationSettings,
        preprocess_colabfold_msas,
    )
    from openfold3.projects.of3_all_atom.config.inference_query_format import (
        InferenceQuerySet,
    )

    msa_settings = MsaComputationSettings.from_config_with_cli_override(
        output_dir, msa_computation_settings_yaml
    )
    msa_settings._set_workspace_root(
        output_dir / "openfold3_intermediates" / "colabfold_msas"
    )
    try:
        query_set = InferenceQuerySet.from_json(query_json)
        query_set = preprocess_colabfold_msas(
            inference_query_set=query_set,
            compute_settings=msa_settings,
        )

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
