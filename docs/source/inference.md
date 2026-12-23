# OpenFold3 Inference

Welcome to the Documentation for running inference with OpenFold3, our fully open source, trainable, PyTorch-based reproduction of DeepMind’s AlphaFold3. OpenFold3 implements the features described in [AlphaFold3 *Nature* paper](https://www.nature.com/articles/s41586-024-07487-w).

This guide covers how to use OpenFold3 to make structure predictions.

## 1. Inference features

OpenFold3 replicates the full set of input features described in the *AlphaFold3* publication. All features of AlphaFold3 are **fully implemented and supported in training**. We are actively working on integrating the same functionalities into the inference pipeline.

Below is the current status of inference feature support by molecule type:

### 1.1 Protein

Supported:

- Prediction with MSA
  - using ColabFold MSA pipeline
  - using pre-computed MSAs
- Prediction without MSA
- OpenFold3's own MSA generation pipeline
- Template-based prediction
  - using ColabFold template alignments
  - using pre-computed template alignments
  - using direct CIF template files (no alignments required)
- Non-canonical residues

Coming soon:

- Covalently modified residues and other cross-chain covalent bonds

### 1.2 DNA

Supported:

- Prediction without MSA (per AF3 default)
- Non-canonical residues

Coming soon:

- Covalently modified residues and other cross-chain covalent bonds

### 1.3 RNA

Supported:

- Prediction with MSA, using OpenFold3's own MSA generation pipeline
- Prediction without MSA
- OpenFold3's own MSA generation pipeline
- Non-canonical residues

Coming soon:

- Template-based prediction
- Covalently modified residues and other cross-chain covalent bonds
- Protein-RNA MSA pairing

### 1.4 Ligand

Supported:

- Non-covalent ligands

Coming soon:

- Covalently bound ligands
- Polymeric ligands such as glycans

## 2. Pre-requisites

- OpenFold3 Environment. See [OpenFold3 Installation](https://github.com/aqlaboratory/openfold-3/blob/main/docs/source/Installation.md) for instructions on how to build this environment.
- OpenFold3 Model Parameters. See {ref}`OpenFold3 Setup <setup-openfold3-parameters>` for an easy option to download model parameters.

## 3. Running OpenFold3 Inference

A prediction job can be submitted with the following command:

```bash
run_openfold predict --query-json=<query_json>
```

Sample input query jsons can be found in the [examples/example_inference_inputs](https://github.com/aqlaboratory/openfold-3/tree/main/examples/example_inference_inputs) directory.

Full output directories are provided on the [OpenFold HuggingFace repo](https://huggingface.co/OpenFold/OpenFold3/tree/main/examples). These include:

- Single-chain protein (monomer) -- Ubiquitin (PDB: 1UBQ)
- Multi-chain protein with identical chains (homomer) -- GCN4 leucine zipper (PDB: 2ZTA)
- Multi-chain protein with different chains (multimer) -- Deoxy human hemoglobin (PDB: 1A3N)
- Protein-ligand complex -- Mcl-1 with small molecule inhibitor (PDB: 5FDR)

### 3.1 Input Data: Query JSON

Queries can include any combination of single- or multi-chain proteins, with or without ligands, and may contain multiple such complexes. <br/>
Input is provided via a `query.json` file — a structured JSON document that defines each query, its constituent chains, chain types (e.g., protein, DNA, ligand) and sequences or molecular graphs. Optionally, the query can include paths to precomputed protein or RNA MSAs. <br/>
See {doc}`OpenFold3 input format <input_format_reference>` for instructions on how to specify your input data.

### 3.2 Inference Modes by MSA Input

OpenFold3 currently supports three inference modes with respect to MSAs:

- 🚀 With ColabFold MSA Server (default)
- 📂 With Precomputed MSAs
- 🚫 Without MSAs (MSA-free)

Each mode shares the same command structure but differs in how MSAs are provided or generated.

(default-inference)=

#### 3.2.1 🚀 Inference with ColabFold MSA Server (Default)

This mode automatically generates MSAs using the ColabFold server. Only protein sequences are sent to the server. We recommend this mode if you only have a couple of structures to predict.

```bash
run_openfold predict \
    --query-json /path/to/query.json \
    --use-msa-server \
    --output-dir /path/to/output/
```

This command uses the `run_openfold` binary, for which the source code is available [here](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/run_openfold.py).

**Required arguments**

- `--query-json` *(Path)*
  - Path to the input query JSON file.

**Optional arguments**

- `--inference-ckpt-name` *(str, optional)*

  - Name of model checkpoint from a supported list to be used for inference.
  - Overrides `inference_ckpt_path` and `inference_ckpt_name` in the runner yaml. See {doc}`parameters_reference`.
  - Mutually exclusive with `--inference-ckpt-path`

- `--inference-ckpt-path` *(Path, optional)*

  - Path to a model checkpoint file (`.pt` file) to be used for inference.
  - Overrides `inference_ckpt_path` and `inference_ckpt_name` in the runner yaml. See {doc}`parameters_reference`.
  - Mutually exclusive with `--inference-ckpt-name`

- `--use-msa-server` *(bool, optional, default = True)*

  - Whether to use the ColabFold server for MSA generation.

- `--output-dir` *(Path, optional, default = `test_train_output/`)*

  - Directory where outputs will be written.

- `--num-diffusion-samples` *(int, optional, default = 5)*

  - Number of diffusion samples per query.

- `--num-model-seeds` *(int, optional)*

  - Number of random seeds to use per query, generated from the fixed starting seed `42`. Overrides `experiment_settings.seeds` and `experiment_settings.num_seeds` in the `runner.yml`.
  - To select specific seeds or another starting seed, use the runner yaml. See {ref}`Custom Random Seeds section <custom-random-seeds-inference>` below.

- `--runner-yaml` *(Path, optional, default = null)*

  - YAML config for full control over model and data parameters. See the {doc}`configuration reference <configuration_reference>` and [full configuration reference file](https://github.com/aqlaboratory/openfold-3/blob/main/examples/reference_full_config/full_config.yml) for all available options.
  - See the {ref}`runner yaml section below for more information <33-customized-inference-settings-using-runneryml>`

📝 *Notes*:

- Only protein sequences are submitted to the ColabFold server so this mode only uses MSAs for protein chains.
- All arguments can also be set via `runner_yaml`, but command-line flags take precedence and will override values specified in the YAML file (see [Customized Inference Settings](33-customized-inference-settings-using-runneryml) for details).

#### 3.2.2 📂 Inference with Precomputed MSAs

This mode allows inference using MSA files prepared manually or by external tools. We recommend this mode for high-throughput screeing applications where you want to run hundreds or thousands of predictions. See the {doc}`precomputed MSA documentation <precomputed_msa_how_to>` for a step-by-step tutorial, the {doc}`MSA generation guide <precomputed_msa_generation_how_to>` for using our MSA generation pipeline and the {doc}`precomputed MSA explanatory document <precomputed_msa_explanation>` for a more in-depth explanation on how precomputed MSA handling works.

An example query json with a sample of how the alignment directories can be formatted is available [here](https://huggingface.co/OpenFold/OpenFold3/tree/main/examples/multimer_precomputed_msa)

```bash
run_openfold predict \
    --query-json /path/to/query_precomputed.json \
    --use-msa-server=False \
    --output-dir /path/to/output/ \
    --runner-yaml /path/to/inference_precomputed.yml
```

(323-inference-without-msas)=

#### 3.2.3 🚫 Inference Without MSAs

You can run OpenFold3 without MSAs. Prediction performance may be worse than predictions that use MSAs

```bash
run_openfold predict \
    --query-json /path/to/query.json \
    --use-msa-server=False \
    --output-dir /path/to/output/ \
    --runner-yaml /path/to/inference.yml
```

(33-customized-inference-settings-using-runneryml)=

### 3.3 Customized Inference Settings Using `runner.yml`

OpenFold3 provides extensive customization options through a `runner.yml` configuration file. This file allows you to override the default settings defined in [`validator.py`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/entry_points/validator.py) and customize the inference behavior to your needs.

We provide several example runner files in our [examples directory](https://github.com/aqlaboratory/openfold-3/tree/main/examples/example_runner_yamls) that demonstrate common use cases like:

- Running on multiple GPUs
- Using low memory settings
- Customizing output formats
- Enabling cuEquivariance kernels
- Enabling AMD ROCm Triton kernels
- Saving MSA and Template processing outputs
- And more

For a complete reference of all available configuration options:

- See our [full configuration example](https://github.com/aqlaboratory/openfold-3/tree/main/examples/reference_full_config/full_config.yml) with all possible settings
- Read the detailed [configuration reference documentation](https://github.com/aqlaboratory/openfold-3/blob/main/docs/source/configuration_reference.md) that explains each setting

**Important Note on Model Parameter Customization:**

The default settings of the model are defined in [`openfold3/projects/of3_all_atom/config/model_config.py`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/config/model_config.py#L87)

The model parameters section of the configuration may by passing an update in the `runner.yml` under the `custom` field in `model_update`. See the [`cuequivariance.yml` example](https://github.com/aqlaboratory/openfold-3/blob/main/examples/example_runner_yamls/cuequivariance.yml) for one such update.

Note that CLI arguments take precedence over configuration file settings.

#### 🏠 Persistent User-Default Configuration

OpenFold3 automatically searches for a base `runner.yml` at `$OPENFOLD_CACHE/runner.yml` (defaults to `~/.openfold3/runner.yml`). If found, it applies these settings globally without requiring the `--runner-yaml` flag.

*Note: The path of the loaded default configuration is tracked in `experiment_config.json` under `"user_default_runner_yaml_path"`.*

Below we'll walk through some of the most common configuration scenarios and how to implement them:

(inference-run-on-multiple-gpus)=

#### 🖥️ Run on Multiple GPUs or Nodes

The inference pipeline (as well as training) is backed by[ `Pytorch Lightning`](https://lightning.ai/docs/pytorch/stable/), which allows us to automatically distribute large batch jobs of multiple predictions across all available GPUs and nodes. To enable distributed inference, specify the hardware configuration under [`pl_trainer_args`](https://github.com/aqlaboratory/openfold-3/blob/aadafc70bcb9e609954161660314fcf133d5f7c4/openfold3/entry_points/validator.py#L141) in your `runner.yml`:

```yaml
pl_trainer_args:
  devices: 4      # Default: 1
  num_nodes: 1    # Default: 1
```

______________________________________________________________________

(custom-random-seeds-inference)=

#### 🌱 Change the random seeds for the model

By default, only 1 random model seed is used with 5 diffusion samples, in which case, one inference run will be performed, yielding 5 output structures using the same seed.

Given `n` queries, `m` seeds and `l` diffusion samples, the model will perform `n × m` independent forward passes and produce `n × m × l` predicted structures.

A custom list of random seeds can be provided to the `runner.yml` under [`experiment_settings`](https://github.com/aqlaboratory/openfold-3/blob/aadafc70bcb9e609954161660314fcf133d5f7c4/openfold3/entry_points/validator.py#L120) in the following format

```yaml
experiment_settings:
  seeds:
    - 100
    - 101
    - ...
```

Alternatively, give a starting seed and the number of seeds to generate from it. The starting seed itself is not one of the generated seeds:

```yaml
experiment_settings:
  seeds: 100
  num_seeds: 3
```

resolves to

```yaml
experiment_settings:
  seeds:
    - 625644691
    - 3310491232
    - 3030156252
```

Giving `num_seeds` with a list of seeds, or a single seed without `num_seeds`, is an error. The dumped `experiment_config.json` includes only the generated seeds and no `num_seeds`.

The `--num-model-seeds N` command line option replaces these settings: it is a shortcut for `seeds: 42` and `num_seeds: N` (as above, 42 is not itself one of the seeds). Unless `data_module_args.data_seed` is set, the data seed is the first model seed.

______________________________________________________________________

#### 📦 Output in PDB Format

Change the structure output format from `cif` to `pdb` using [`output_writer_settings`](https://github.com/aqlaboratory/openfold-3/blob/aadafc70bcb9e609954161660314fcf133d5f7c4/openfold3/entry_points/validator.py#L170):

```yaml
output_writer_settings:
  structure_format: pdb    # Default: cif
```

______________________________________________________________________

(output-model-embeddings)=

#### 📦 Output single and pair model embeddings

To save model embeddings, add the field `write_latent_outputs` to the `output_writer_settings` i.e.:

```yaml
output_writer_settings:
  write_latent_outputs: True
```

______________________________________________________________________

#### ⏩ Skip full confidence model outputs

OpenFold3 writes both aggregated confidence scores and full, per-atom confidence scores. See [Prediction Outputs](41-prediction-outputs) for more information.

For large inference jobs, especially jobs with many seeds, it is useful to skip the full confidence score generation to save disk space. This can be done with the following settings

```yaml
output_writer_settings:
  write_full_confidence_scores: False
```

______________________________________________________________________

(resume-interrupted-run)=

#### ⏯️ Resume an interrupted run

To resume an interrupted run, rerun it with the same configuration and output directory, and enable `skip_existing`:

```yaml
experiment_settings:
  skip_existing: true
```

A seed of a query counts as completed if a structure file exists for each of its diffusion samples. Completed seeds are not predicted again, and queries whose seeds have all completed are skipped entirely. The outputs of a seed are written only after its prediction has finished, so an interrupted seed usually leaves no files and is simply predicted again. The seeds and the number of diffusion samples must match the original run, otherwise no seed is recognised as completed.

The run-level files `experiment_config.json`, `model_config.json`, `inference_query_set.json` and `summary.txt` are overwritten by the resumed run and describe only that run.

With the default settings, the features for a seed do not depend on which other seeds are predicted in the same run. With `dataset_config_kwargs.msa.subsample_main: true` or `dataset_config_kwargs.template.take_top_k: false`, the resumed seeds can differ slightly from the result of an uninterrupted run.

______________________________________________________________________

(inference-low-memory-mode)=

#### 🧠 Low Memory Mode

To run inference on larger queries to run on limited memory, add the following to apply the [model presets](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/config/model_setting_presets.yml) to run in low memory mode.

Note: These settings cause the pairformer embedding output from the diffusion samples to be computed sequentially. Significant slowdowns may occur, especially for large number of diffusion samples.

```yaml
model_update:
  presets:
    - predict  # required for inference
    - low_mem
```

______________________________________________________________________

#### 🔴 AMD ROCm Inference with Triton Kernels

On AMD GPUs, OpenFold3 can use native Triton kernels for the Evoformer attention and TriangleMultiplicativeUpdate layers instead of the default CUDA-specific kernels.

First, install PyTorch for ROCm and openfold3 (see [Installation](https://github.com/aqlaboratory/openfold-3/blob/main/docs/source/Installation.md)).
Then enable the Triton kernels in your `runner.yml` using the provided [`triton.yml`](https://github.com/aqlaboratory/openfold-3/blob/main/examples/example_runner_yamls/triton.yml) example:

```yaml
model_update:
  presets:
    - predict
  custom:
    settings:
      memory:
        eval:
          use_triton_triangle_kernels: true
          use_deepspeed_evo_attention: false
          use_cueq_triangle_kernels: false
```

```bash
run_openfold predict \
    --query-json /path/to/query.json \
    --output-dir /path/to/output/ \
    --runner-yaml examples/example_runner_yamls/triton.yml
```

> **Note on first-run compilation**: Triton JIT-compiles kernels on first use and caches them to `~/.triton/cache`. The compilation is a one-time cost per unique sequence length per machine; subsequent runs at the same length incur no overhead.

______________________________________________________________________

#### 🍎 Apple Silicon (MPS) Inference

On Apple Silicon Macs, OpenFold3 automatically detects and uses the MPS backend -- no `runner.yml` changes are required.

Install the `openfold3-base` pixi environment (see [Installation](https://github.com/aqlaboratory/openfold-3/blob/main/docs/source/Installation.md)), then run the same minimal command as any other platform:

```bash
run_openfold predict --query-json=/path/to/query.json --output-dir=/path/to/output/
```

MPS inference is currently ~3-5x faster than CPU-only inference for the same query.

______________________________________________________________________

(inference-template-settings)=

#### 🧬 Template Date Cutoff and Structures

**Template date cutoff.** By default, inference applies no template date cutoff. For benchmarking, set one in the runner yaml:

```yaml
dataset_config_kwargs:
  template:
    max_release_date: 2021-09-30  # inclusive
```

`template_preprocessor_settings.max_release_date` was removed: any value there, `null` included, is an error that names `dataset_config_kwargs.template.max_release_date`. The other removed template options are listed in the {ref}`configuration reference <full-ref-removed-template-options>`.

**Template structures.** Before prediction, a template hit covered by the template metadata index (`template_preprocessor_settings.metadata_path`) is loaded from the index's structure arrays (`structure_array_directory`). Any other hit needs its mmCIF file: a local one (`structure_directory`, then the run's downloads), or otherwise a download from RCSB if `fetch_missing_structures` is set; its chains then reuse an existing structure array or one is written for this run. With a template metadata index (`metadata_path`), hits it covers need no parsing or download, and when the cutoff is on or before the date of the mirror the index was built from, a hit missing from the index is skipped without a download. Structures are never downloaded while the model runs. See the {doc}`template how-to <template_how_to>` for the details and limits.

(inference-cif-direct-templates)=

#### 🧬 CIF Direct Template Mode

OpenFold3 supports providing template structures directly as CIF files, including gzip-compressed `.cif.gz` files, without requiring pre-computed template alignments. Compressed CIF files can be supplied directly; manual decompression is not required. Without `template_cif_chain_ids` (automatic mode), the system:

1. Parses each provided CIF file
2. Extracts all protein chains and their sequences
3. Aligns each chain to your query sequence with Kalign
4. Keeps the best matching chain of each file, by sequence identity × coverage, if its score is at least `cif_direct_min_score`, and uses the best `n_templates` of them

This is particularly useful for stateless inference environments or when you have specific template structures but no alignment files.

**Usage:**

In your query JSON, specify `template_cif_paths` instead of `template_alignment_file_path`:

```json
{
    "queries": {
        "my_query": {
            "chains": [
                {
                    "molecule_type": "protein",
                    "chain_ids": ["A"],
                    "sequence": "MKLLVVDDAGQKFT...",
                    "template_cif_paths": [
                        "path/to/template1.cif.gz",
                        "path/to/template2.cif",
                        "path/to/template3.cif"
                    ],
                    "template_cif_chain_ids": ["A", "C", "B"]
                }
            ]
        }
    }
}
```

Optionally, use `template_cif_chain_ids` (explicit mode) to name the chain of every CIF file, by its label chain ID: the named chains are used in the given order, with no score threshold, and at most 4 files can be given this way. The two modes cannot be mixed, so the list must not contain `null`.

**Configuration:**

You can adjust the minimum score threshold of automatic mode in your `runner.yml`:

```yaml
template_preprocessor_settings:
  cif_direct_min_score: 0.1  # Default: 0.1 (seq_identity × coverage)
```

**Notes:**

- In automatic mode, only the best matching chain per file is used as a template
- The `template_cif_paths` field cannot be used together with `template_alignment_file_path`
- This mode is currently supported for protein chains only
- See {ref}`CIF Direct Templates <23-cif-direct-templates>` for the errors raised for invalid inputs

______________________________________________________________________

### 3.4 Customized ColabFold MSA Server Settings Using `runner.yml`

All settings for the ColabFold server and outputs can be set under [`msa_computation_settings`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/core/data/tools/colabfold_msa_server.py)

(34-saving-msa-outputs)=

#### Saving MSA outputs

OpenFold saves both forms of MSA output by default:

- OpenFold-formatted alignments are saved to `<output_dir>/msas/<run-id>`.
- Raw ColabFold server outputs are saved to `<output_dir>/msas/raw/<run-id>`.

When temporary MSA work is needed, each run uses a unique workspace. OpenFold removes that workspace when the command finishes normally or exits through a handled error. The saved files are a record of that run. OpenFold does not automatically reuse them as a cache.

By default, temporary MSA and template files live beside the prediction output:

```text
<output_dir>/
└── openfold3_intermediates/
    ├── colabfold_msas/
    │   └── <run-id>/
    └── template_data/
        └── <run-id>/
            ├── template_structures/          # downloaded template structures
            ├── template_structure_arrays/    # structure arrays of the used chains
            ├── template_alignments/          # alignments converted from .m8 hit tables
            └── template_metadata.sqlite      # metadata of the templates resolved for this run
```

Downloads and structure arrays are shared by the runs that use the same template
output directory. Each run writes its `template_metadata.sqlite` and converted
alignments there, replacing those of an earlier run, so runs that share an explicitly
set directory must not run at the same time.

OpenFold creates these directories only when needed. After normal completion or a
handled error, it removes the default template directory, which the run created and
owns, if `cleanup_msa_dir` is `true`, unless
`template_preprocessor_settings.save_template_data` is `true`. `save_template_data`
takes precedence. An explicitly set `template_preprocessor_settings.output_directory` is
never removed. A process or node crash may leave intermediate directories under the
output directory.

To rerun a saved `inference_query_set.json`, leave the JSON unedited and pass
`--use-msa-server false`. It names the MSAs and template alignments of the original run,
so these files must still exist (for ColabFold results, `save_openfold_outputs: true`,
the default). The templates are selected again from the alignments, and their structures
are downloaded again. To rerun without downloads, keep the template data of the original
run (`save_template_data: true`) and read its structures:

```yaml
template_preprocessor_settings:
  structure_directory: <original template output directory>/template_structures
  fetch_missing_structures: false
```

You can turn off either output in `runner.yml`:

```yaml
msa_computation_settings:
  save_openfold_outputs: true
  save_colabfold_outputs: false
```

For multi-node inference, the output directory and any explicit intermediate
paths must be visible to every node.

Set `colabfold_output_dir` when raw records need a different parent directory.
Each run still receives its own child directory there.

OpenFold copies raw files as soon as the ColabFold server query finishes. It saves the formatted alignments after MSA processing completes. Each per-chain file or directory uses the sequence hash as its name. `save_mappings` includes the chain, sequence, and representative ID mappings in the organized OpenFold record.

Set `msa_output_directory` to save the OpenFold-formatted alignments to an exact directory instead of the default per-run directory. OpenFold still uses and removes a separate temporary workspace. If `colabfold_output_dir` is not set, the raw files are saved under `<msa_output_directory>/raw`. Existing exact destinations remain supported, but OpenFold does not automatically read them as a cache.

##### Running the MSA server separately

Use `align-msa-server` when you want to generate alignments before running prediction. Put all queries for the job in one query JSON so OpenFold can deduplicate the server requests across that set.

```bash
run_openfold align-msa-server \
    --query-json queries.json \
    --output-dir output/alignments
```

The command writes the alignments and `query_msa.json` under `output/alignments`. The paths in that JSON remain valid after the separate temporary workspace is removed. The command always saves the organized alignments because the JSON depends on them. Pass this JSON to `predict` with `--use-msa-server false` to use the saved alignments without querying the server again.

______________________________________________________________________

#### Use a Privately Hosted ColabFold MSA Server

Specify the URL of your private MSA server with the `server_url` field:

```yaml
msa_computation_settings:
  server_url: https://my.private.colabfold.server
```

______________________________________________________________________

#### Save MSAs in A3M Format

Choose the file format for saving MSAs retrieved from ColabFold:

```yaml
msa_computation_settings:
  msa_file_format: a3m     # Options: a3m, npz (default: npz)
```

(35-using-pocket-constraints)=

### 3.5 Using Pocket Constraints

Use Pocket Constraints to guide ligand binding in the pocket during inference time using directed diffusion seeds. See {ref}`Section 4 of the input format reference <4-pocket-constraints>` for more information on how to specify a pocket constraint.

Pocket Constraints can be enabled / disabled using the following runner yaml settings. Other settings such as the amount of jitter and conformer settings may also be tuned, please see the {ref}`Pocket Sampling Settings reference <full-ref-pocket-sampling-settings>`.

```yaml
dataset_config_kwargs:
  pocket_sampling:
    enabled: True  # default
```

## 4. Model Outputs

The inference pipeline creates a dedicated output directory for each query, named by the corresponding query key (for example, `query_1` or `3hfm` when a PDB ID is provided). Prediction results are stored there. By default, saved MSA records are stored under `<output_dir>/msas`.

(41-prediction-outputs)=

### 4.1 Prediction Outputs (`query/seed/`)

Each seed produces `l` (number of diffusion samples) structure predictions, and their associated confidence scores, stored in subdirectories named after the query, seed and the index of the diffusion sample, e.g.:

```bash
<output_directory>
 ├── query_1
	 └── seed_42
        ├── query_1_seed_42_sample_1_model.cif
        ├── query_1_seed_42_sample_1_confidences.json
        ├── query_1_seed_42_sample_1_confidences_aggregated.json
        └── timing.json
```

- `*_model.cif` (or `.pdb`): Final predicted 3D structure (with per-atom pLDDT in B-factor if `.pdb`).

- `*_confidences.json`: Per-atom confidence scores:

  - `plddt`: Predicted Local Distance Difference Test

  - `pae`: Predicted Aligned Error

  - `pde`: Predicted Distance Error

- `*_confidences_aggregated.json`: Aggregated metric:

  - `avg_plddt` - Average pLDDT over structure

  - `gpde` - Global Predicted Distance Error (see AF3 SI Section 5.7 Eq. 16)

  - `ptm` - Predicted TM score of a full complex (SI §5.9.1)

  - `iptm` - Interface variant of a predicted TM score of a full complex (SI §5.9.1)

  - `disorder` - Average relative solvent accessible surface area (RASA) over all protein atoms (§5.9.3, item 1)

  - `has_clash` - Whether any pair of polymer chains has steric clashes (0.0 if no clashes, 1.0 otherwise)

  - `sample_ranking_score` - Weighted sum of `ptm`, `iptm`, `disorder`, `has_clash`. Used to rank predictions (SI §5.9.3, item 1)

  - `chain_ptm` - Per-chain predicted TM score (SI §5.9.1)

  - `chain_pair_iptm` - Interface variant of predicted TM score of each chain pairs (SI §5.9.1, §5.9.3, item 3)

  - `bespoke_iptm` - Average `chain_pair_iptm` between each chain of a pair and all other chains. Used to rank interface predictions (SI § 5.9.3, item 3)

- `timing.json`: The runtime for the submitted query (s), not including the runtime for any MSA computations.

### 4.2 Processed MSAs (`main/` and `paired/`)

Only created if `--use-msa-server=True`. <br/>
Processed MSAs for each unique chain are saved as `.npz` files used to create input features for OpenFold3.
If a chain is reused across multiple queries, its MSA is only computed once and named after the first occurrence. This reduces the number of queries to the ColabFold server.

For a sequence with two representative chains, the final output directory would have this format:

```bash
<output_dir>/msas/<run-id>
├── main
│   ├── <hash of sequence A>.npz
│   └── <hash of sequence B>.npz
├── mappings
│   ├── chain_id_to_rep_id.json
│   ├── query_name_to_complex_id.json
│   ├── README.md
│   ├── rep_id_to_seq.json  # hash to sequence mapping
│   └── seq_to_rep_id.json
└── paired
    └── <hash of concatenation of sequences A and B>
        ├── <hash of sequence A>.npz
        └── <hash of sequence B>.npz
```

If a query is a heteromeric protein complex (has at least two different protein chains) and `--use-msa-server` is enabled, **paired MSAs** are also generated.
If a set of chains with a specific stoichiometry is reused across multiple queries, for example if the same heterodimer is screened against multiple small molecule ligands, its set of paired MSAs is only computed once and named after the first occurrence. This reduces the number of queries to the ColabFold server.

```bash
<output_dir>/msas/<run-id>
 ├── paired
    └── <hash of concatenation of sequences A and B>
        ├── <hash of sequence A>.npz
        └── <hash of sequence B>.npz
```

In summary, we submit a total of 1 + n queries to the ColabFold MSA server per run - one query for the set of all unqiue protein sequences in the inference query json file (unpaired/main MSAs) and n additional queries for the collection of unqiue protein chain combinations for heteromeric complexes (paired MSAs).

The MSA deduplication behavior is also present for precomputed MSAs. See the {ref}`chain deduplication utility <4-msa-reusing-utility>` section for details.

Raw ColabFold `.a3m` files and helper scripts are saved under `<colabfold_output_dir>/<run-id>`. During inference, the parent defaults to `<output_dir>/msas/raw` when `msa_output_directory` is not set.

### 4.3 Mapping outputs (`mappings/`)

The mapping files describe the sequences and representative IDs in the saved MSA record. When the same explicit `msa_output_directory` is reused, the `rep_id_to_seq.json` and `seq_to_rep_id.json` mappings gain the new sequences, while the other mappings are overwritten.

```bash
<output_dir>/msas/<run-id>
 ├── paired
    └── <hash of concatenation of sequences A and B>
        ├── <hash of sequence A>.npz
        └── <hash of sequence B>.npz
```

### 4.4 Query Metadata

There are several system-generated files that record the state of submitted inference job.

- [Inference Query Set](441-inference-query-set-json) -- Input query and references to auxiliary files (e.g. MSA alignments and template files)
- [Model Config](442-model-config-json) - Model settings, e.g. architecture and memory settings
- [Experiment Config](443-experiment-config-json) -- Experiment settings for the inference run

(441-inference-query-set-json)=

#### 4.4.1 Inference Query Set (`inference_query_set.json`)

This file representing the full input query in a validated internal format defined by [this Pydantic schema](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/config/inference_query_format.py).

- Created automatically from the original `query.json`.

- If `--use-msa-server=True`, automatically populates:

  - `main_msa_file_paths`: Paths to single-chain `.a3m` or `.npz` files

  - `paired_msa_file_paths`: Paths to paired `.a3m` or `.npz` files (if heteromer input)

  Note: Refer to the {doc}`Precomputed MSA Documentation <precomputed_msa_how_to>` for how to specify these fields if you want to use precomputed MSAs instead of MSAs from the Colabfold server.

- If `--use-templates=True`, automatically populates:

  - `template_alignment_file_path`: Path to the raw template alignment (`.sto`, `.sto.zst`, `.a3m`, `.a3m.zst`) or hit table (`.m8`) of the chain, as given or as written by the ColabFold MSA server. It is never rewritten: an `.m8` file keeps its path, and its converted alignment is kept under the run's template output directory. A path to a template cache entry `.npz` of earlier versions is an error; point the field at the raw alignment instead.

  - `template_cif_paths`: List of paths to CIF template files when using {ref}`CIF direct template mode <inference-cif-direct-templates>`. This field is mutually exclusive with `template_alignment_file_path`.

  - `template_cif_chain_ids`: List of label chain IDs to use from each corresponding CIF file in `template_cif_paths` (explicit mode). Must name a chain for every file; leave the field out for automatic chain selection.

  - `template_entry_chain_ids`: Deprecated: ignored with a warning and will be removed. The templates of a chain are selected from its alignment.

  Note: Refer to the {doc}`Template How-To Documentation <template_how_to>` for how to specify these fields if you want to use precomputed template alignments instead of Colabfold alignments for template inputs, or see {ref}`CIF Direct Template Mode <inference-cif-direct-templates>` for using template structures directly without alignments.

(442-model-config-json)=

#### 4.4.2 Model Config (`model_config.json`)

This file represents the model settings used to perform inference. The config follows the model configuration file defined [here](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/config/model_config.py)
This file represents the model settings used to perform inference. The config follows the model configuration file defined [here](../../openfold3/projects/of3_all_atom/config/model_config.py#L71).

(443-experiment-config-json)=

#### 4.4.3 Experiment Config (`experiment_config.json`)

This file records the entire state of the experiment, as defined by the [InferenceExperimentConfig pydantic model](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/entry_points/validator.py#L347).

**🔗 Example:**

See the full multimer output for [Deoxy human hemoglobin](https://huggingface.co/OpenFold/OpenFold3/tree/main/examples/output_multimer_with_colabfold_msas), generated with `run_multimer.sh`. This published example predates the per-run MSA directory layout described above, so it keeps the `colabfold_msas` and `colabfold_templates` directories directly in the output directory.

When processing multimer inputs (e.g., hemoglobin α + β chains), OpenFold3 automatically:

- Requests paired MSAs from the ColabFold server
- Stores raw alignments in `raw/paired/` temporarily
- Converts them into per-chain `.npz` alignments in [`paired/`](https://huggingface.co/OpenFold/OpenFold3/tree/main/examples/output_multimer_with_colabfold_msas/colabfold_msas/paired)

### 4.5 Embeddings

At inference you can instruct the model to produce the pair-rep and single-rep embeddings by {ref}`adjusting the output_writer_settings in your runner.yaml <output-model-embeddings>`.

This will cause the model to produce a `*_latent_output.pt`, which can be loaded like so and has the following shape.

```python
output = torch.load("*_latent_output.pt")
print(output.keys())
["si_trunk", "zij_trunk", "atom_positions_predicted"]
```

If you want to change these outputs, the code is in the [model.py](../../openfold3/projects/of3_all_atom/model.py#L384-L388)
