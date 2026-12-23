# OpenFold3 Configuration Reference

The [`full_config.yml` file](https://github.com/aqlaboratory/openfold-3/blob/main/examples/reference_full_config/full_config.yml) is a comprehensive reference configuration file that demonstrates all available configuration options for OpenFold3 inference and training experiments. This file is located at `examples/reference_full_config/full_config.yml` and serves as a complete example of all configurable settings.

## 1. Overview

The configuration file is organized into sections and subsections corresponding to Pydantic model classes defined in the OpenFold3 codebase. When you provide a `runner.yml` file, it applies on top of the default settings defined in [`validator.py`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/entry_points/validator.py).

## 2. Important Notes

- **Selective Configuration**: Only specify the settings you want to change. A config section that is a Pydantic model (a fixed set of keys) keeps the defaults of unspecified options. Any other value, including a list or a dict (open-ended keys), replaces the default as a whole. Currently, the only dict with a non-empty default is `max_seq_counts`.
- **Default Cache Configuration**: Placing a `runner.yml` in `$OPENFOLD_CACHE` (or `~/.openfold3/runner.yml`) automatically sets it as the baseline configuration for all inference runs. This is merged with any explicitly passed `--runner-yaml` file.
- **Command-line Priority**: Command-line arguments take precedence and will override any values specified in the YAML file.
- **Reference Implementation**: The full configuration file serves as a reference - create your own simplified runner YAML based on your specific needs. See `examples/example_runner_yamls/` for common usage examples.

## 3. Configuration Sections

### 3.1. Experiment Settings (`experiment_settings`)

Defines overall experiment parameters, including execution mode and seed configuration.

**Pydantic Model**: [`InferenceExperimentSettings`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/entry_points/validator.py#L247)

**All Options**:

- `mode` *(ValidModeType)*: Experiment mode - `predict` or `train` (default: `predict`)
- `output_dir` *(Path)*: Directory where outputs will be written (default: `./`)
- `log_dir` *(Path | None)*: Directory for logs (default: `null`)
- `fp32_matmul_precision` *(str)*: fp32 matmul precision, passed to [`torch.set_float32_matmul_precision`](https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html) - `highest`, `high` or `medium`. Also selects the precision of fp32 matmuls in OpenFold3's Triton kernels. The `--use_tf32` option of `run_openfold` overrides it: `true` sets `high`, `false` sets `highest` (default: `high` for `predict`, `highest` for `train`)
- `seeds` *(int | list[int])*: List of random seeds for inference, or a starting seed to generate `num_seeds` seeds from. A single int is only valid if `num_seeds` is set (default: `[42]`)
- `num_seeds` *(int | None)*: Number of seeds to generate from the starting seed in `seeds`. Only valid when `seeds` is a single seed (default: `null`)
- `use_msa_server` *(bool)*: Whether to use ColabFold MSA server (default: `true`)
- `use_templates` *(bool)*: Whether to use template structures (default: `true`)
- `skip_existing` *(bool)*: Skip `(query, seed)` pairs whose structures already exist for all diffusion samples (default: `false`). See {ref}`Resume an interrupted run <resume-interrupted-run>`.

**Example**:

```yaml
experiment_settings:
  mode: predict
  output_dir: ./results
  seeds: [42, 100, 200]
  use_msa_server: true
```

______________________________________________________________________

### 3.2. PyTorch Lightning Trainer Args (`pl_trainer_args`)

Configures the PyTorch Lightning trainer for distributed training and multi-GPU inference.

**Pydantic Model**: [`PlTrainerArgs`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/entry_points/validator.py#L121)

Any [`pl.Trainer` argument](https://lightning.ai/docs/pytorch/stable/common/trainer.html#trainer-class-api) can be set here and is passed through to `pl.Trainer`. The options below are the ones OpenFold3 adds, uses itself, or gives a different default from Lightning's. OpenFold3 sets `default_root_dir` (to `experiment_settings.output_dir`), `strategy`, `callbacks` and `logger` itself, so setting them here is an error. `profiler` cannot be set here when the top-level `profiler.enabled` is `true`.

**OpenFold3 Defaults and Options**:

- `max_epochs` *(int)*: Maximum number of training epochs (default: `1000` always, even when `max_steps` is set)
- `accelerator` *(str)*: Device type - `gpu` or `cpu` (default: `gpu`)
- `precision` *(int | str)*: Numerical precision - `32-true`, `16-mixed`, etc. (default: `32-true`)
- `num_nodes` *(int)*: Number of compute nodes (default: `1`)
- `devices` *(int)*: Number of GPUs per node; must be positive (default: `1`)
- `log_every_n_steps` *(int)*: Logging frequency in steps (default: `1`)
- `enable_checkpointing` *(bool)*: Save checkpoints during training, as configured in `checkpoint_config` (default: `true`)
- `enable_model_summary` *(bool)*: Enable model summary (default: `false`)
- `enable_progress_bar` *(bool)*: Show the progress bar (default: `true`)
- `accumulate_grad_batches` *(int)*: Number of batches to accumulate gradients over (default: `1`)
- `gradient_clip_val`, `gradient_clip_algorithm`: Set during training from the model config's `settings.gradient_clipping`; setting a different value here is an error
- `use_distributed_sampler` *(bool)*: Split prediction data across devices; must be `true` for training (default: `true`)
- `deepspeed_config_path` *(Path | None)*: Path to DeepSpeed configuration file (default: `null`)
- `distributed_timeout` *(timedelta | None)*: Timeout for distributed operations (default: `PT30M`)
- `mpi_plugin` *(bool)*: Use MPI plugin (default: `false`)
- `cluster_environment` *(str)*: How distributed ranks are launched and discovered (default: `auto`).
  - **Default (`auto`)**: ranks are managed by SLURM only when `run_openfold` was launched with `srun`. Otherwise, including `run_openfold` called directly from an sbatch script, OpenFold3 starts all `devices` ranks itself. This is the same for 1 GPU and for multiple GPUs.
  - **Changing it**: set `local` to always start the ranks locally and ignore the scheduler, `slurm` to always let SLURM manage the ranks (launch with `srun --ntasks-per-node=<devices>`), or `mpi` to use MPI (requires `mpi4py`). Set it here or with `run_openfold predict --cluster-environment <value>`.
  - **More**: Lightning's [cluster environments](https://github.com/Lightning-AI/pytorch-lightning/blob/2.6.5/docs/source-pytorch/extensions/plugins.rst#cluster-environments) and [SLURM guide](https://github.com/Lightning-AI/pytorch-lightning/blob/2.6.5/docs/source-pytorch/clouds/cluster_advanced.rst#run-on-a-slurm-managed-cluster).

**Example**:

```yaml
pl_trainer_args:
  devices: 4
  num_nodes: 1
  precision: 16-mixed
```

______________________________________________________________________

### 3.3. Model Update (`model_update`)

Specifies model presets and custom architecture modifications.

**Pydantic Model**: [`InferenceModelUpdate`/`TrainingModelUpdate`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/project_entry.py), subclasses of `ModelUpdate` with the mode's default presets

**All Options**:

- `presets` *(list[str])*: List of model presets to apply (default: `[predict]` for inference, `[train]` for training). A `model_update` that leaves out `presets` keeps the default list; one that gives `presets` replaces it, so list `predict` (or `train`) along with any other presets
  - `predict`: Inference configuration (required for inference)
  - `low_mem`: Low memory mode for large structures
- `custom` *(dict)*: Custom model configuration overrides (default: `{}`).
  Keys follow the model config tree.
  `architecture.diffusion_module.diffusion_module.cache_pair_bias`
  *(bool, default `false`)* caches each diffusion block's pair bias
  across denoising steps. Inference only, about 3.00U when enabled.
  The atom-pair term is always cached and has no flag.

**Example**:

```yaml
model_update:
  presets:
    - predict
    - low_mem
  custom:
    architecture:
      diffusion_module:
        diffusion_module:
          cache_pair_bias: false
```

______________________________________________________________________

### 3.4. Checkpoint and Cache Paths

**Pydantic Model**: Fields on [`InferenceExperimentConfig`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/entry_points/validator.py#L347)

**All Options**:

- `inference_ckpt_name` *(str | None)*: Name of the model checkpoint to use.
  - Must be a key in [`OPENFOLD_MODEL_CHECKPOINT_REGISTRY`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/entry_points/parameters.py#L29)
  - Default: `openbind-2025-06-30-174k`
  - Mutually exclusive with `inference_ckpt_path`
- `inference_ckpt_path` *(Path | None)*: Path to model checkpoint file (`.pt` file)
  - If not set, the file for `inference_ckpt_name` in the checkpoint directory is used, where the checkpoint directory is the one recorded in the `<cache_path>/ckpt_root` file (or `cache_path` itself if the file doesn't exist). The parameter file must already exist; `setup_openfold` downloads it.
  - Mutually exclusive with `inference_ckpt_name`
- `cache_path` *(Path | None)*: Directory for storing cached model parameters
  - Default: `$OPENFOLD_CACHE` or `$HOME/.openfold3/`
- `user_default_runner_yaml_path` *(Path | None)*: Path to the automatically loaded user-default `runner.yml`. Recorded in `experiment_config.json` for run traceability.

______________________________________________________________________

### 3.5. Data Module Args (`data_module_args`)

Configures data loading and processing.

**Pydantic Model**: [`DataModuleArgs`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/entry_points/validator.py#L110)

**All Options**:

- `batch_size` *(int)*: Batch size (default: `1`)
- `data_seed` *(int | None)*: Random seed for data processing (default: `42`)
- `num_workers` *(int)*: Number of data loading workers (default: `10`)
- `num_workers_validation` *(int)*: Number of workers for validation (default: `4`)
- `epoch_len` *(int)*: Length of training epoch (default: `4`)

**Example**:

```yaml
data_module_args:
  batch_size: 1
  num_workers: 8
```

______________________________________________________________________

### 3.6 Checkpoint Configuration (`checkpoint_config`)

Configures Checkpoint writing settings, which are passed to [pl.ModelCheckpoint callback](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.ModelCheckpoint.html).

______________________________________________________________________

### 3.7. Dataset Config Kwargs (`dataset_config_kwargs`)

Configures MSA, template, and pocket sampling feature generation.

**Pydantic Model**: [`InferenceDatasetConfigKwargs`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/config/dataset_configs.py#L270)

**All Options**:

- `ccd_file_path` *(FilePath | None)*: Path to Chemical Component Dictionary file, uses CCD from Biotite if null (default: `null`)
- `msa` *(InferenceMSASettings)*: MSA processing settings (see below)
- `template` *(InferenceTemplateSettings)*: Template processing settings (see below)
- `pocket_sampling` *(PocketSamplingSettings)*: Pocket-guided ligand proposal sampling settings (see below)

#### 3.7.1. MSA Settings (`msa`)

Controls how MSAs are parsed and processed into features.

**Pydantic Model**: [`InferenceMSASettings`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/config/dataset_config_components.py), a subclass of `MSASettings` with the inference defaults

**All Options**:

- `max_rows_paired` *(int)*: Maximum rows for paired MSAs (default: `8191`)
- `max_rows` *(int)*: Maximum total MSA rows (default: `16384`)
- `subsample_with_bands` *(bool)*: Use MMSeqs2-style subsampling (default: `false`, not currently supported)
- `subsample_main` *(bool)*: Apply per-chain main MSA subsampling (default: `false`)
- `min_chains_paired_partial` *(int)*: Minimum chains for partial pairing (default: `2`)
- `pairing_mask_keys` *(list[str])*: Masks to apply during pairing (default: `["shared_by_two", "less_than_600"]`)
- `moltypes` *(list[MoleculeType])*: Molecule types to process (default: `[0, 1]` for protein and RNA)
- `max_seq_counts` *(dict[str, int])*: Max sequences to read from each MSA file, by file name (default includes: uniref90_hits: 10000, uniprot_hits: 50000, etc.). `.sto`/`.a3m` files not named here are not parsed. Setting it replaces the whole default, so list every MSA file to parse. A count of `0` reads no sequences from that file, including `.npz` files.
- `msas_to_pair` *(list[str])*: MSA files to use for online pairing (default: `["uniprot_hits", "uniprot"]`)
- `aln_order` *(list)*: Order to vertically concatenate MSA files (default includes: uniref90_hits, bfd_uniclust_hits, etc.)
- `paired_msa_order` *(list)*: Order to vertically concatenrate pre-paired MSAs (default: `["colabfold_paired"]`)

**Example**:

```yaml
dataset_config_kwargs:
  msa:
    max_rows: 16384
    max_rows_paired: 8191
    moltypes: [0, 1]  # protein and RNA
```

#### 3.7.2. Template Settings (`template`)

Controls template structure processing.

**Pydantic Model**: [`InferenceTemplateSettings`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/config/dataset_config_components.py), a subclass of `TemplateSettings` with the inference defaults

**All Options**:

- `n_templates` *(int)*: Number of templates to use (default: `4`)
- `take_top_k` *(bool)*: Use top K templates by quality (default: `true`)
- `min_n_tokens_per_chain` *(int)*: Minimum number of tokens a chain has to have for it to get template features (default: `5`)

**Example**:

```yaml
dataset_config_kwargs:
  template:
    n_templates: 4
    take_top_k: true
```

(full-ref-pocket-sampling-settings)=

#### 3.7.3 Pocket Sampling Settings (`pocket_sampling`)

Controls pocket-guided ligand proposal sampling and refinement. These settings only take effect when a query supplies a `pocket_constraint`; the presence of that constraint enables proposal sampling by default.

**Pydantic Model**: [`PocketSamplingSettings`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/core/config/pocket_sampling_config.py#L28)

**All Options**:

- `enabled` *(bool)*: Whether pocket-guided proposal sampling runs when a query provides a `pocket_constraint`; useful for ablations without changing the input JSON (default: `true`)
- `num_parents` *(int)*: Number of de-novo rollout parents to seed refinement from, capped by `no_rollout_samples` at runtime (default: `16`, minimum: `1`)
- `candidates` *(int)*: Number of random rigid ligand proposals to rank before diversity filtering (default: `1024`, minimum: `1`)
- `noise_frac` *(float)*: Fraction of the diffusion schedule to complete before starting the refinement pass (default: `0.75`, range: `0.0`–`1.0`)
- `ligand_jitter` *(float)*: Ligand-only coordinate jitter in Angstroms applied before refinement, so repeated samples from the same seed do not follow identical trajectories (default: `0.25`, minimum: `0.0`)
- `center_jitter` *(float)*: Pocket-center proposal jitter in Angstroms, exploring placements around the residue set centroid (default: `4.0`, minimum: `0.0`)
- `surface_jitter` *(float)*: Pocket-surface proposal jitter in Angstroms, exploring local contacts around individual pocket atoms (default: `1.5`, minimum: `0.0`)
- `vdw_buffer` *(float)*: Clash screening uses van der Waals radii multiplied by `(1 - vdw_buffer)`, allowing imperfect poses while rejecting severe overlaps (default: `0.225`, minimum: `0.0`)
- `diversity_rmsd` *(float)*: Minimum heavy-atom RMSD in Angstroms between selected ligand proposals (default: `0.5`, minimum: `0.0`)
- `rdkit_num_conformers` *(int)*: Number of RDKit conformers to generate for the ligand ensemble; set to `0` to disable RDKit conformer generation (default: `32`, minimum: `0`)
- `rdkit_conformer_rng` *(int)*: Random seed for deterministic RDKit conformer embedding (default: `0`)
- `rdkit_conformer_prune_rmsd` *(float)*: RDKit embedding RMSD pruning threshold; disabled by default so OF3 proposal ranking, not RDKit, controls diversity (default: `0.0`, minimum: `0.0`)
- `rdkit_conformer_max_iters` *(int)*: Maximum number of force-field optimization iterations per RDKit conformer (default: `200`, minimum: `1`)

**Example**:

```yaml
dataset_config_kwargs:
  pocket_sampling:
    enabled: true
    num_parents: 16
    candidates: 1024
    noise_frac: 0.75
```

______________________________________________________________________

### 3.8. Output Writer Settings (`output_writer_settings`)

Configures the format of output files.

**Pydantic Model**: [`OutputWritingSettings`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/entry_points/validator.py#L141)

**All Options**:

- `structure_format` *(Literal["pdb", "cif", "cif.gz"])*: Output format (default: `cif`)
- `full_confidence_output_format` *(Literal["json", "npz"])*: Confidence output format (default: `json`)
- `full_confidence_output_dtype` *(Literal["float32", "float16"])*: Data type for confidence scores when using npz format (default: `float16`)
- `write_features` *(bool)*: Write intermediate features (default: `false`)
- `write_latent_outputs` *(bool)*: Write model intermediate outputs (default: `false`)
- `write_full_confidence_scores` *(bool)*: Write full confidence scores, e.g. PAE, PDE, PLDDT (default: `true`)

**Example**:

```yaml
output_writer_settings:
  structure_format: pdb
  full_confidence_output_format: json
```

______________________________________________________________________

### 3.9. MSA Computation Settings (`msa_computation_settings`)

Configures the ColabFold MSA server integration.

**Pydantic Model**: [`MsaComputationSettings`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/core/data/tools/colabfold_msa_server.py)

**All Options**:

- `msa_file_format` *(Literal["npz", "a3m"])*: Format for saved MSAs (default: `npz`)
- `server_user_agent` *(str)*: User agent string (default: `openfold`)
- `server_url` *(Url)*: ColabFold server URL (default: `https://api.colabfold.com`)
- `save_mappings` *(bool)*: Save sequence ID mappings (default: `true`)
- `msa_output_directory` *(Path | None)*: Optional exact destination for OpenFold-formatted alignments (default during inference: `<output_dir>/msas/<run-id>`)
- `save_openfold_outputs` *(bool)*: Save OpenFold-formatted alignments (default: `true`)
- `save_colabfold_outputs` *(bool)*: Save raw ColabFold server outputs (default: `true`)
- `colabfold_output_dir` *(Path | None)*: Optional parent directory for raw ColabFold run records (default during inference when `msa_output_directory` is not set: `<output_dir>/msas/raw`)
- `cleanup_msa_dir` *(bool)*: Remove the template directory created by the run during cleanup (default: `true`), unless `template_preprocessor_settings.save_template_data` is `true`. The MSA workspace is always removed, and explicit template output directories are preserved.

When temporary MSA work is needed, each command uses a unique workspace under its output directory. The workspace is removed after normal completion or a handled error.

**Example**:

```yaml
msa_computation_settings:
  msa_file_format: npz
  save_openfold_outputs: true
  save_colabfold_outputs: false
```

______________________________________________________________________

### 3.10. Template Preprocessor Settings (`template_preprocessor_settings`)

Configures template structure preprocessing and filtering.

**Pydantic Model**: [`TemplatePreprocessorSettings`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/core/data/pipelines/preprocessing/template.py#L1459)

**All Options**:

- `mode` *(Literal["train", "predict"])*: Processing mode (default: `predict`)
- `moltypes` *(list[MoleculeType])*: Molecule types to process (default: `[0]` for protein)
- `max_sequences_parse` *(int)*: Max sequences to parse (default: `200`)
- `max_seq_id` *(float | None)*: Maximum sequence identity threshold (default: `null`)
- `min_align` *(float | None)*: Minimum alignment coverage (default: `null`)
- `min_len` *(int | None)*: Minimum aligned residues (default: `null`)
- `max_release_date` *(datetime | None)*: Maximum template release date (default: `null`)
- `min_release_date_diff` *(int | None)*: Train mode only. Minimum days between a structure's release and its templates' release; inference queries have no release date, so use `max_release_date` there (default: `null`)
- `max_templates` *(int)*: Maximum templates per chain (default: `20`)
- `cif_direct_min_score` *(float)*: CIF-direct mode only. Minimum sequence identity × query coverage for a template chain to be used (default: `0.1`)
- `min_f_resolved` *(float)*: Minimum fraction of resolved residues for a template to be valid; only used when template structure arrays and precache entries are computed separately from the template cache (default: `0.1`)
- `fetch_missing_structures` *(bool)*: Fetch missing structures from PDB (default: `true`)
- `create_precache` *(bool)*: Cache template structure data (default: `false`)
- `preparse_structures` *(bool)*: Preparse structures into .npz files (default: `false`)
- `create_logs` *(bool)*: Create preprocessing logs (default: `false`)
- `n_processes` *(int)*: Number of preprocessing processes (default: `1`)
- `worker_pool` *(str)*: Run the `n_processes` workers as separate processes (`process`) or as threads in the calling process (`thread`); threads start faster and are easier to debug, processes run in parallel (default: `process`)
- `chunksize` *(int)*: Tasks per worker in multiprocessing (default: `1`)
- `preprocess_timeout` *(int)*: Maximum preprocessing time in seconds (default: `60`)
- `structure_directory` *(Path | None)*: Directory for template structures. During inference, the implicit default is `<output_directory>/template_structures`. If unset and every templated chain reuses a saved template cache entry, OpenFold reads structures from the `template_structures` directory next to the `template_cache` directory containing those entries.
- `structure_file_format` *(str)*: File format of structures - `cif` or `pdb` (default: `cif`)
- `output_directory` *(Path | None)*: Output directory for templates. During inference, the implicit default is `<output_dir>/openfold3_intermediates/template_data/<run-id>`.
- `save_template_data` *(bool)*: Keep the implicit inference template directory after the run (default: `false`). Takes precedence over `msa_computation_settings.cleanup_msa_dir`.
- `precache_directory` *(Path | None)*: Directory for template precache (default: `null`)
- `structure_array_directory` *(Path | None)*: Directory for preparsed structures (default: `null`)
- `cache_directory` *(Path | None)*: Directory for template cache. During inference, the implicit default is `<output_directory>/template_cache`.
- `log_directory` *(Path | None)*: Directory for logs (default: `null`)
- `ccd_file_path` *(Path | None)*: Path to Chemical Component Dictionary file (default: `null`)
- `template_alignment_directory` *(Path | None)*: Train mode only. Directory with one `<rep_id>/colabfold_template.m8` per alignment representative, the layout `align-msa-server` writes; template IDs must use label chain IDs (default: `null`)
- `alignment_representatives_fasta` *(Path | None)*: Train mode only. FASTA mapping alignment representative IDs (headers) to their sequences, one line each (default: `null`)

**Example**:

```yaml
template_preprocessor_settings:
  mode: predict
  max_templates: 20
  fetch_missing_structures: true
```

Explicit template paths override these inference defaults.

When running [`preprocess_template_alignments_new_of3.py`](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/preprocess_template_alignments_new_of3.py), `mode` follows `--input_set_type`, and `--output_directory` replaces `output_directory`, `cache_directory` and `log_directory`. `precache_directory` and `structure_array_directory` are used when given. The settings used are saved as `template_preprocessor_settings.json` in the output directory.

______________________________________________________________________

## 4. Default Values Reference

For the complete list of default values, see the Pydantic model classes in:

- [`openfold3/entry_points/validator.py`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/entry_points/validator.py) - Main configuration classes
- [`openfold3/projects/of3_all_atom/config/dataset_config_components.py`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/config/dataset_config_components.py) - MSA and template settings
- [`openfold3/core/data/tools/colabfold_msa_server.py`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/core/data/tools/colabfold_msa_server.py) - MSA server settings
- [`openfold3/core/data/pipelines/preprocessing/template.py`](http://github.com/aqlaboratory/openfold-3/blob/main/openfold3/core/data/pipelines/preprocessing/template.py) - Template preprocessing settings
- [`openfold3/core/config/pocket_sampling_config.py`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/core/config/pocket_sampling_config.py) - Pocket sampling settings
