# OpenFold3 Training Data Pipeline

## Overview

This guide walks through preparing PDB structure data for OpenFold3 training. The pipeline converts raw PDB files into the preprocessed format consumed by the training script.

All output files directly required as an input to the training script are **marked in bold with an asterisk (\*)**. There is full flexibility in modifying the pipeline as long as it generates these required outputs, though it's recommended to stick to the format below.

```{tip}
For detailed format specifications on the metadata and training/validation dataset caches, see the extended doc at {doc}`Understanding Dataset Caches <understanding_dataset_caches>`.
```

```{figure} ../imgs/data_pipeline_overview.png
---
class: only-light
alt: Data Pipeline Overview
---
```

```{figure} ../imgs/data_pipeline_overview_dark.png
---
class: only-dark
alt: Data Pipeline Overview
---
```

## 1. PDB Preprocessing

### 1.1 Structure Download

Structure preprocessing recursively discovers `.cif` files below the input directory. Each file must have a unique filename stem because the stem is used as its structure ID and output directory name. We provide an example download script at [scripts/download_pdb_mmcif.sh](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/download_pdb_mmcif.sh).

### 1.2 CCD Preprocessing (recommended but optional)

We employ [Biotite](https://www.biotite-python.org/latest/index.html) for preprocessing, which relies on the Chemical Component Dictionary (CCD) for bond handling and structure parsing. By default it uses its own internal CCD copy, but when working with a specific PDB snapshot it can be cleaner to use the matching CCD version. This script prepares a CCD file for use with Biotite.

Script: [scripts/data_preprocessing/preprocess_ccd_biotite.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/preprocess_ccd_biotite.py)

```bash
# Example usage with a fresh CCD
wget https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz
gunzip components.cif.gz
python scripts/data_preprocessing/preprocess_ccd_biotite.py components.cif components.bcif
```

### 1.3 Structure Preprocessing

The core structure preprocessing converts raw PDB mmCIF files into an efficient `.npz` format storing Biotite `AtomArray`s, as well as a JSON index of all PDB contents. It performs the following steps:

- **Parsing** structures using Biotite (bioassembly expansion, bond reading, chain renumbering to numerical IDs, entity/chain/molecule type assignment)
- **Cleaning up** structures following the AlphaFold3 SI §2.5.4 protocol (residue conversions, removal of waters/hydrogens/clashing chains, adding unresolved atoms, etc.)
- **Generating reference molecules** with RDKit conformers for each unique ligand (saved as **SDF files\***)
- **Extracting metadata** into a `metadata.json` with structure-level, chain-level, and interface-level information

Before structure parsing, each input is checked against the minimum schema required by
the preprocessing workflow. The validator reports all missing categories and data items
in one error. Each file must contain exactly one named data block; this name becomes the
structure ID. The required data items are:

- `_atom_site`: `group_PDB`, `type_symbol`, `label_atom_id`, `label_comp_id`,
  `label_asym_id`, `label_entity_id`, `label_seq_id`, `Cartn_x`, `Cartn_y`,
  `Cartn_z`, and `pdbx_PDB_model_num`
- `_chem_comp`: `id` and `type`
- `_entity_poly`: `entity_id` and `pdbx_seq_one_letter_code_can`
- `_entity_poly_seq`: `entity_id`, `num`, and `mon_id`
- `_exptl`: `method`
- `_pdbx_audit_revision_history`: `revision_date`

Resolution metadata and `_struct_asym` are not read by the current ingestion path.
Biological-assembly records may be omitted, in which case preprocessing uses the
asymmetric unit. If `_pdbx_struct_assembly_gen` is present, its operation fields and
the corresponding `_pdbx_struct_oper_list` are required. Using
`--max-polymer-chains` additionally requires
`_pdbx_struct_assembly.oligomeric_count`.

Script: [scripts/data_preprocessing/preprocess_pdb_of3.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/preprocess_pdb_of3.py)

Output: per-structure directories with **NPZ\***, FASTA, and optionally CIF files, plus a **metadata.json\*** and **reference molecule SDF files\***:

```
structure_files/
├── 101m
│   └── 101m.cif
│   └── 101m.fasta
│   └── 101m.npz
├── 102l
│   └── 102l.cif
│   └── 102l.fasta
│   └── 102l.npz
├── ...

reference_molecules/
├── ATP.sdf
├── TRP.sdf
├── ...

metadata.json
```

## 2. Alignments

### 2.1 MSA Generation

AlphaFold3 training requires MSA generation against several sequence databases. This is computationally demanding and should be expected to take long for larger datasets.

Script: [scripts/snakemake_msa/MSA_Snakefile](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/snakemake_msa/MSA_Snakefile)

Instructions on how to run are in the {doc}`MSA generation how-to <precomputed_msa_generation_how_to>`. To simplify inferring the sequences to run, the PDB structure preprocessing saves `.fasta` files with sequence information alongside every preprocessed structure. The script at [scripts/data_preprocessing/collect_preprocessed_fastas.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/collect_preprocessed_fastas.py) and the [`consolidate_preprocessed_fastas`](https://github.com/aqlaboratory/openfold-3/blob/14e921c2dda9675064ad74d19a9edc7868ab75dd/openfold3/core/data/io/sequence/fasta.py#L70) utility may provide a helpful reference for collating these.

````{note}
OpenFold3 infers the full sequence of polymers from the `pdbx_seq_one_letter_code_can` field and `_entity_poly_seq` records in order to add any unresolved atoms or residues explicitly to the preprocessed structures. This means that any gaps in the structure caused by unresolved residues should have an appropriate spacing in their residue IDs, and the residue ID numbers should match to the residue IDs of the full sequence of the construct incrementally numbered from 1. This works out of the box for PDB structures, but may need special consideration when fine-tuning on custom structures:

```
Full sequence: M G S S H H H S G L  V  P  R  G  S  H  M  A  S  M  V  E  L
Residue IDs:   - - - - - - - 8 9 10 11 12 13 14 15 16 17 18 -  -  21 22 -
```

````

The output will be a single directory with subdirectories containing the alignments for each chain:

```
pdb_msas_completed/
├── 102l_A
│   ├── bfd_uniref_hits.a3m
│   ├── hmm_output.sto
│   ├── mgnify_hits.sto
│   ├── uniprot_hits.sto
│   └── uniref90_hits.sto
├── 106m_A
│   ├── ...
```

(msa-representatives-file)=

### 2.2 MSA Representatives File

Since MSAs only need to be generated per unique sequence, we use a "representatives file" to map each MSA directory name to its query sequence. This is used downstream to associate training chains with their corresponding MSA.

Script: [scripts/utils/generate_representatives_from_msa_directory.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/utils/generate_representatives_from_msa_directory.py)

Example output `MSA_representatives.fasta`:

```
>100d_A
MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSP
>100d_B
SNISRQAYADMFGPTVGDKVRLADTELWIEVEDDLTTAVI
>...
```

### 2.3 MSA Preprocessing

We convert the raw MSA files into storage- and I/O-efficient npz format to speed up the DataLoader during training.

Script: [scripts/data_preprocessing/preparse_alignments_of3.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/preparse_alignments_of3.py)

Output: per-chain **NPZ files\*** containing the full MSA information:

```
alignment_cache/
├── 100d_A.npz
├── 100d_B.npz
├── 102l_A.npz
├── ...
```

## 3. Dataset Cache Creation

### 3.1 Training Cache

The metadata cache generated in PDB preprocessing creates an index of the whole PDB and is subsetted to a final training cache. Following AF3, we apply lightweight filtering (e.g., resolution \<= 9.0 A, release date cutoffs), cluster chains and interfaces for balanced sampling during training, and map each chain to its corresponding MSA representative.

Script: [scripts/data_preprocessing/create_pdb-weighted_training_dataset_cache.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/create_pdb-weighted_training_dataset_cache.py)

Clustering follows AF3 SI §2.5.3:

- **Protein chains**: 40% sequence identity (MMSeqs2)
- **Peptide chains** (< 10 residues): 100% sequence identity
- **Nucleic acid chains**: 100% sequence identity
- **Small molecule chains**: 100% canonical SMILES identity
- **Interfaces**: sorted tuple of individual chain cluster IDs

Output: **training_cache.json\***

### 3.2 Validation Cache

Similarly, we create a validation set with additional homology filtering against the training set, following AF3 SI §5.8. This applies stricter filtering (resolution \<= 4.5 A, token limits) and labels each chain/interface with homology and metric eligibility information. Requires the training cache as input.

Script: [scripts/data_preprocessing/create_pdb_validation_dataset_cache.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/create_pdb_validation_dataset_cache.py)

Output: **validation_cache.json\***

## 4. Templates

### 4.1 Template Structure Preprocessing

We preparse the raw potential template structures (typically the full PDB) into npz files for efficient DataLoader access.

Script: [scripts/data_preprocessing/preprocess_template_structures_of3.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/preprocess_template_structures_of3.py)

Output: individual **NPZ files\*** for each chain in the template pool:

```
template_structure_arrays/
├── 101m
│   ├── 101m_A.npz
│   ├── 101m_B.npz
│   ├── 101m_C.npz
│   └── chain_id_to_moltype.npz
├── 102l
│   ├── 102l_A.npz
│   └── chain_id_to_moltype.npz
├── ...
```

Every chain of the requested molecule types is written, whether or not it is ever a template hit, so the directory can be reused for any dataset. `chain_id_to_moltype.npz` maps each written chain to its molecule type; template precache creation reads it and skips entries without one, so keep it with the arrays.

### 4.2 Template Cache

As the final step, template alignments are preprocessed per dataset (training and validation separately). This creates NPZ files storing template ranks, release dates, and residue-token correspondences, and adds the list of template IDs to the respective dataset cache.

Script: [scripts/data_preprocessing/preprocess_template_alignments_new_of3.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/preprocess_template_alignments_new_of3.py)

Inputs:

- The dataset cache from step 3 (`training_cache.json` or the validation cache).
- Template alignments: one `<rep_id>/colabfold_template.m8` per alignment representative, where `<rep_id>` is the chain's `alignment_representative_id` in the dataset cache. Template IDs must use label chain IDs (`<pdb_id>_<label_asym_id>`). ColabFold names its hits by author chain ID, which `align-msa-server` remaps to label chain IDs when it writes this layout.
- The representatives FASTA, in the format of the {ref}`MSA representatives file <msa-representatives-file>`.
- The template structures, and optionally the structure arrays from step 4.1.

Example:

```
python scripts/data_preprocessing/preprocess_template_alignments_new_of3.py \
    --input_set_path training_cache.json \
    --output_directory train_template_data \
    --input_set_type train \
    --runner_yaml template_preprocessing.yml
```

with `template_preprocessing.yml`:

```
template_preprocessor_settings:
  structure_directory: <path/to/template/structures>
  structure_array_directory: <path/to/template_structure_arrays>
  template_alignment_directory: <path/to/template_alignments>
  alignment_representatives_fasta: <path/to/MSA_representatives.fasta>
  min_release_date_diff: 60
  fetch_missing_structures: false
  preparse_structures: true
  n_processes: 16
```

`structure_array_directory` points at the arrays from step 4.1; with `preparse_structures: true`, any hit structures missing from it are preparsed into it. Without it, structure arrays are written to `<output_directory>/template_structure_arrays`. Template release dates are filtered per structure: a template must be released at least `min_release_date_diff` days before the structure it is used for.

Output: everything goes to `--output_directory`; `output_directory`, `cache_directory` and `log_directory` in the YAML are ignored.

```
train_template_data/
├── training_cache.json                   # input dataset cache, with template IDs added
├── template_preprocessor_settings.json   # settings used for this run
├── template_cache/
│   ├── 102l_A.npz
│   ├── 103l_A.npz
│   ├── ...
└── template_structure_arrays/            # unless structure_array_directory is given
```

The updated `training_cache.json` is the final input to the training script; set the dataset's `template_cache_directory` to `train_template_data/template_cache` and `template_structure_array_directory` to the structure arrays (see {doc}`training <training>`). Representatives without a template alignment get no templates, and are listed in a warning; if none of the dataset cache's representatives has one, the script fails, since the alignments do not belong to the dataset cache.
