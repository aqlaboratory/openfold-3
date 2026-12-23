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

Templates are selected from the raw template alignments while samples are loaded, so the dataset caches carry no template information and there is no per-dataset template preprocessing. Training reads three template inputs, all built once from the same mmCIF mirror and shared by every dataset: the template structure arrays, the template metadata index and, for the PDB datasets, the PDB alignment store. The monomer distillation datasets read their template alignments directly.

The template alignments must be hmmsearch/hmmalign output against `pdb_seqres.txt`; see {ref}`Template Alignment File Format <11-template-aligment-file-format>` for the format.

(data-pipeline-template-data)=

### 4.1 Template Data

The three commands below are run in this order. Every output path must not exist yet: the builders never overwrite, so build to a new path, check it, and point the configs at it. The input directories are only read.

**1. CCD SQLite.** The Chemical Component Dictionary in a SQLite file, built from the `components.cif` matching the mirror. It also stores the one-letter code of each component, which template sequences are built with.

Script: [scripts/data_preprocessing/build_ccd_sqlite.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/build_ccd_sqlite.py)

```bash
python scripts/data_preprocessing/build_ccd_sqlite.py \
    --components-cif components.cif \
    --source-date 2026-10-15 \
    --output-path components.2026-10-15.sqlite
```

**2. Template structure arrays and metadata index.** One pass over a flat mmCIF mirror (`<pdb_id>.cif` files, with lowercase PDB IDs): each entry is parsed and cleaned once, its protein chains are written as structure arrays, and the metadata index gets one record per protein chain with its release date, author and label chain IDs, full sequence and resolved residues. Both outputs are moved into place only if no release date is later than `--snapshot-date`, the date the mirror was copied. The snapshot date must appear in the index's file name.

Script: [scripts/data_preprocessing/build_template_metadata.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/build_template_metadata.py)

```bash
python scripts/data_preprocessing/build_template_metadata.py \
    --mmcif-directory pdb_mmcif/ \
    --snapshot-date 2026-10-15 \
    --ccd-file components.2026-10-15.sqlite \
    --structure-array-directory template_structure_arrays/ \
    --output-path template_metadata.2026-10-15.sqlite
```

Output: **template_metadata.2026-10-15.sqlite\*** and the **structure arrays\***:

```
template_structure_arrays/
├── 101m
│   ├── 101m_A.npz
│   └── chain_id_to_moltype.npz
├── 102l
│   ├── 102l_A.npz
│   └── chain_id_to_moltype.npz
├── ...
```

The arrays are named by label chain ID.

**3. PDB alignment store.** The template alignments of all PDB alignment representatives, `<alignment_representative_id>/hmm_output.sto` below one directory, in one SQLite file. Empty alignments are recorded as such, and representatives without the file get no entry.

Script: [scripts/data_preprocessing/convert_template_alignments.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/convert_template_alignments.py)

```bash
python scripts/data_preprocessing/convert_template_alignments.py \
    --alignment-root pdb_template_alignments/ \
    --filename hmm_output.sto \
    --out pdb_template_alignments.sqlite
```

Output: **pdb_template_alignments.sqlite\***

The monomer distillation sets need no store: their datasets read `<alignment_representative_id>/hmm_output.sto.zst` (or `hmm_output.sto`) from the alignment directory directly. For the monomer distillation sets on S3 this is the `raw/` directory (`raw/<mgy_id>/hmm_output.sto` or `.sto.zst`); `use_roda_monomer_format` does not affect templates. Training does not read ColabFold `.m8` hit tables; compute template alignments with hmmsearch/hmmalign instead.

In training, the alignments in the store and those of the monomer datasets follow two rules. The first row of each alignment must be the query; an alignment without a query row is an `alignment_error` and gives its chains no templates. An empty alignment (one whose content, after decompression, is empty or whitespace only) means no hits only if an `EMPTY_TEMPLATE_OK` file is next to it; without the marker it is an `alignment_error`.

### 4.2 Training Configuration

Set the template fields of each dataset in `dataset_paths` (see {ref}`Training Dataset Paths <full-ref-training-dataset-paths>`):

```yaml
dataset_paths:
  weighted-pdb:
    # ...
    template_alignment_db_path: pdb_template_alignments.sqlite
    template_metadata_path: template_metadata.2026-10-15.sqlite
    template_structure_array_directory: template_structure_arrays/
    template_structures_directory: null
    template_file_format: npz
```

Monomer datasets set `template_alignment_directory` instead of `template_alignment_db_path`. Instead of the arrays, templates can be read from the mmCIF mirror itself (`template_structures_directory` with `template_file_format: cif` and the CCD SQLite as `ccd_file`), which is slower. The removed `template_cache_directory` is an error if present, and dataset caches no longer need template IDs. The template alignment preprocessing script `preprocess_template_alignments_new_of3.py` was removed with the template cache.

The single-pass builder replaces the separate structure preprocessing for training. [scripts/data_preprocessing/preprocess_template_structures_of3.py](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/preprocess_template_structures_of3.py) still writes structure arrays in the same layout from any directory of template structures, for inference (see {doc}`template_how_to`); those arrays have no metadata index.
