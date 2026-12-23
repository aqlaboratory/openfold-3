# Running OpenFold3 Inference with Templates

This document contains instructions on how to use template information for OF3 predictions. OpenFold3 supports two template modes:

1. **Alignment-based templates** (traditional): Requires template alignments and template structures
2. **CIF direct templates** (simplified): Requires only template CIF files, no alignments needed

For alignment-based templates, we assume you already generated all of your template alignments or intend to fetch them from Colabfold on-the-fly. If you do not have any precomputed template alignments and do not want to use Colabfold, refer to our {doc}`MSA Generation Guide <precomputed_msa_generation_how_to>` before consulting this document.

If you need further clarifications on how some of the template components of our inference pipeline work, refer to {doc}`this explanatory document <template_explanation>`.

The template pipeline currently supports monomeric templates and has been tested for protein chains only.

The main steps detailed in this guide are:

1. {ref}`Providing files for template featurization <1-template-files>`
2. {ref}`Adding template information to the inference query json <2-specifying-template-information-in-the-inference-query-file>`
3. {ref}`High-throughput workflow support <3-optimizations-for-high-throughput-workflows>`
4. {ref}`Template outputs of an inference run <4-template-outputs-of-a-run>`

(1-template-files)=

## 1. Template Files

OpenFold3 supports two modes for providing template information:

### Alignment-Based Mode (Traditional)

Requires query-to-template **alignments** and template **structures**. Sections 1.1 and 1.2 below describe the required file formats.

### CIF Direct Mode (Simplified)

Requires only template **CIF files**. The system automatically aligns template chains to your query sequence and selects the best matching chain. See {ref}`Section 2.3 <23-cif-direct-templates>` for usage details.

______________________________________________________________________

(11-template-aligment-file-format)=

### 1.1. Template Alignment File Format (Alignment-Based Mode)

Template alignments are given as `sto`, `a3m` or `m8` files; `sto` and `a3m` files can also be zstd-compressed (`.sto.zst`, `.a3m.zst`). Template alignments from the Colabfold server are in `m8` format.

```{important}
**Breaking change.** `sto` and `a3m` template alignments must be hmmsearch/hmmalign output against `pdb_seqres.txt` (the sequences of all PDB polymer chains), with the hit names and descriptions those tools write. The minimal formats accepted by earlier versions (hit names without `/<start>-<end>`, no `length:` token, unaligned `a3m` rows realigned with Kalign) are no longer supported. When the inference inputs are prepared, the first 32 hit rows of each alignment are checked, and a file in another form fails with a `ValueError` that names the file, the reason and the required form. Regenerate such files with hmmsearch/hmmalign, or provide an `m8` hit table instead.
```

Every hit row names a template chain and its span:

- `<pdb_id>_<chain_id>/<start>-<end>`: the PDB entry ID (lowercase, as in `pdb_seqres.txt`) and the **author** chain ID of the template chain, and the 1-based span of the row's residues in the full chain sequence. `<end> - <start> + 1` must equal the number of residues in the row.
- The description contains `length:<N>`, the length of the full chain, and usually `mol:protein`. Rows tagged with another molecule type are skipped; rows without a `mol:` tag are kept.

The first row may be the query. It is recognized by its name, which has no `/<start>-<end>` span and is not a hit name. If present, it must equal the chain's `sequence`; otherwise the chain gets no templates, with a warning. Hits are used in file order. An empty alignment file means no hits.

#### 1.1.1. STO

A Stockholm file as written by hmmsearch (with `-A`) or hmmalign:

1. one `#=GS <name> DE <description>` line per row, in row order, including the query row if present;
2. the alignment rows `<name>    ALIGNED-SEQUENCE`, possibly split across several blocks;
3. a `#=GC RF` line marking the match columns of the query with `x`. Columns without `x` are insertions relative to the query.

```
# STOCKHOLM 1.0

#=GS query        DE mol:protein length:14
#=GS 1abc_A/1-14  DE mol:protein length:120
#=GS 2xyz_B/50-62 DE mol:protein length:180

query           MKLLVVDDAGQKFT
1abc_A/1-14     MKLLVVDDAGQKFT
2xyz_B/50-62    MK-LVVDDAGQKFT
#=GC RF         xxxxxxxxxxxxxx
//
```

Without the query row, the `query` lines are left out and the hits start at the first row. A file without a `#=GC RF` line, or whose first `#=GS` line does not name the first row, is rejected; a later `#=GS` line out of row order ends the alignment at that row.

#### 1.1.2. A3M

An `a3m` file has the same rows in FASTA form:

1. headers: `><pdb_id>_<chain_id>/<start>-<end> <description>`, with `length:<N>` in the description as above; an optional first record `>query` (or another name without a span) holds the query;
2. aligned rows: upper-case letters and `-` are the match columns, one per query residue; lower-case letters are insertions relative to the query. Rows must be aligned.

```
>query
MKLLVVDDAGQKFT
>1abc_A/1-14 mol:protein length:120
MKLLVVDDAGQKFT
>2xyz_B/50-64 mol:protein length:180
MK-LVVDDAaGQKFTt
```

#### 1.1.3. M8

Files in `m8` format are tabular hit tables with 12 (or 13) tab-separated columns, as written by BLAST, MMseqs2 or the Colabfold server. One file holds the hits of **one** query chain; a file with the hits of several queries (e.g. ColabFold's combined `pdb70.m8`) is rejected. Column 2 names the template chain as `<pdb_id>_<chain_id>` and column 11 is the e-value, by which the hits are ordered. For all columns, see https://linsalrob.github.io/ComputationalGenomicsManual/SequenceFileFormats/.

```
query_A	1abc_A	85.7	14	2	0	1	14	50	63	1e-05	28.1
query_A	2xyz_C	71.4	14	4	0	5	18	75	88	2e-03	22.3
```

The chain IDs in column 2 are read as **label** chain IDs (`label_asym_id`). The hit tables of the Colabfold server name author chain IDs; they are remapped to label chain IDs when the server's results are written.

Since `m8` files contain no alignments, each hit's chain sequence is taken from its structure and aligned to the query with Kalign when the inference inputs are prepared. The result is written as an alignment under `<output_directory>/template_alignments/` and used from then on; the query file and the logged query set keep the `.m8` path. With an explicitly set `output_directory`, the converted alignments are kept after the run; the default template directory, which an inference run creates for itself, is removed after the run when `cleanup_msa_dir` is `true` (see {ref}`Saving MSA outputs <34-saving-msa-outputs>`).

### 1.2. Template Structure File Format (Alignment-Based Mode)

For alignment-based templates, template structures currently can only be provided in `cif` format. An upcoming release will add support for parsing templates from `pdb` files.

When the inference inputs are prepared, the structure of each hit is found as follows:

1. A hit covered by a {ref}`template metadata index <313-template-metadata-index>` (`metadata_path`) is loaded from the index's structure arrays in `structure_array_directory`.
2. Any other hit needs its mmCIF file: `<pdb_id>.cif` in your `structure_directory`, then in the run's `<output_directory>/template_structures/`, else a download from RCSB into `<output_directory>/template_structures/`, if `fetch_missing_structures` is set.
3. The chains of an entry read from its mmCIF file then reuse an existing structure array (in `structure_array_directory`, then in the arrays written for this run), or a structure array is written for this run.

At most `max_prepare_resolves` (200) structures are parsed or downloaded per template alignment, and the preparation of each alignment stops after `preprocess_timeout` (300 s), keeping the templates found so far. Hits covered by the metadata index need neither. When the index is used and the template date cutoff is on or before the date of the mirror it was built from, a hit the index does not have is skipped without a download. Your own directories are only read; downloads and arrays go to the run's output directory. Structures are never downloaded while the model runs.

**Note:** For {ref}`CIF direct mode <23-cif-direct-templates>`, template CIF files are specified directly in the query JSON without separate structure directories.

(2-specifying-template-information-in-the-inference-query-file)=

## 2. Specifying Template Information in the Inference Query File

### 2.1. Specifying Alignments (Alignment-Based Mode)

For alignment-based templates, the data pipeline needs to know which template alignment to use for which chain. This information is provided by specifying the {ref}`paths to the alignments <31-protein-chains>` for each chain's `template_alignment_file_path` field in the inference query json file.

Note that when fetching alignments from the Colabfold server, `template_alignment_file_path` fields are automatically populated.

<details>
<summary>Template alignment file path example ...</summary>
<pre><code>
{
    "queries": {
        "example_query": {
            "chains": [
                {
                    "molecule_type": "protein",
                    "chain_ids": "A",
                    "sequence": "GCTLSAEDKAAVERSKMIDRNLREDGEKAAREVKLLLLGAGESGKSTIVKQMKIIHEAGYSEEECKQYKAVVYSNTIQSIIAIIRAMGRLKIDFGDAARADDARQLFVLAGAAEEGFMTAELAGVIKRLWKDSGVQACFNRSREYQLNDSAAYYLNDLDRIAQPNYIPTQQDVLRTRVKTTGIVETHFTFKDLHFKMFDVGAQRSERKKWIHCFEGVTAIIFCVALSDYDLVLAEDEEMNRMHESMKLFDSICNNKWFTDTSIILFLNKKDLFEEKIKKSPLTICYPEYAGSNTYEEAAAYIQCQFEDLNKRKDTKEIYTHFTCATDTKNVQFVFDAVTDVIIKNNLKDCGLF",
                    "template_alignment_file_path": "example_chain_A.sto"
                },
                {
                    "molecule_type": "protein",
                    "chain_ids": "B",
                    "sequence": "MSELDQLRQEAEQLKNQIRDARKACADATLSQITNNIDPVGRIQMRTRRTLRGHLAKIYAMHWGTDSRLLVSASQDGKLIIWDSYTTNKVHAIPLRSSWVMTCAYAPSGNYVACGGLDNICSIYNLKTREGNVRVSRELAGHTGYLSCCRFLDDNQIVTSSGDTTCALWDIETGQQTTTFTGHTGDVMSLSLAPDTRLFVSGACDASAKLWDVREGMCRQTFTGHESDINAICFFPNGNAFATGSDDATCRLFDLRADQELMTYSHDNIICGITSVSFSKSGRLLLAGYDDFNCNVWDALKADRAGVLAGHDNRVSCLGVTDDGMAVATGSWDSFLKIWN",
                    "template_alignment_file_path": "example_chain_B.sto"
                },
                {
                    "molecule_type": "protein",
                    "chain_ids": "C",
                    "sequence": "MASNNTASIAQARKLVEQLKMEANIDRIKVSKAAADLMAYCEAHAKEDPLLTPVPASENPFREKKFFSAIL",
                    "template_alignment_file_path": "example_chain_C.sto"
                },
            ],
        }
    }
}
</code></pre>
</details>

### 2.2. Template Selection (Alignment-Based Mode)

The templates of a chain are selected from its alignment, in file order: rows that are not usable templates (too short, not resolved, released after the date cutoff, ...) are skipped, and the first `n_templates` (4) usable hits are used. The selection rules and their settings are described under {ref}`Template Settings <full-ref-template-settings>`. By default, inference applies no template date cutoff; for benchmarking, set `dataset_config_kwargs.template.max_release_date` (e.g. `2021-09-30`) in the `runner.yml`.

The `template_entry_chain_ids` field is deprecated: the template pipeline no longer writes it, and a query that still has it gets a warning and the field is ignored; it will be removed. To use specific templates, give their structures directly (Section 2.3) or pass an alignment that contains only them.

(23-cif-direct-templates)=

### 2.3. CIF Direct Templates (No Alignments Required)

OpenFold3 supports providing template structures directly as CIF files, including gzip-compressed `.cif.gz` files, without requiring pre-computed template alignments. Compressed CIF files can be supplied directly; manual decompression is not required. This is particularly useful for:

- Stateless inference environments (e.g., NVIDIA Inference Microservices)
- Quick predictions when you have specific template structures
- Simplified workflows without external alignment tools

Template structures given directly are used in one of two modes, chosen per chain.

#### Automatic Mode

Without `template_cif_chain_ids`, each file is searched for its best chain:

1. Parses each provided CIF file and extracts its protein chains and their sequences
2. Aligns each chain sequence to your query sequence with Kalign
3. Scores each chain by `sequence_identity × coverage`
4. Keeps the best chain of each file if its score is at least `cif_direct_min_score`

The kept chains are ranked by score, and the first `n_templates` (4) are used.

```json
{
    "queries": {
        "my_protein": {
            "chains": [
                {
                    "molecule_type": "protein",
                    "chain_ids": ["A", "B"],
                    "sequence": "XRMKQLEDKVEELLSKNYHLENEVARLKKLVGER",
                    "template_cif_paths": [
                        "templates/1dgc.cif.gz",
                        "templates/1ysa.cif",
                        "templates/1zta.cif"
                    ]
                }
            ]
        }
    }
}
```

**Example query files:**

- [Homomer with direct CIF templates](https://github.com/aqlaboratory/openfold-3/blob/main/examples/example_inference_inputs/query_homomer_with_direct_cif_templates.json)
- [Multimer with direct CIF templates](https://github.com/aqlaboratory/openfold-3/blob/main/examples/example_inference_inputs/query_multimer_with_direct_cif_templates.json)

Adjust the minimum score in your `runner.yml`:

```yaml
template_preprocessor_settings:
  cif_direct_min_score: 0.1  # Default: 0.1 (seq_identity × coverage)
```

#### Explicit Mode

With `template_cif_chain_ids`, you name the chain of every file, by its **label** chain ID (`label_asym_id`). The named chains are used as templates in the given order, with no score threshold and no ranking; Kalign only pairs their residues with the query residues. At most 4 files can be given this way.

```json
"template_cif_paths": ["templates/1dgc.cif", "templates/1ysa.cif"],
"template_cif_chain_ids": ["A", "C"]
```

The two modes cannot be mixed in one chain: a chain ID list must name a chain for every file (no `null` entries). These inputs are rejected with a `ValueError`:

- `template_cif_chain_ids` with `null` entries, or without `template_cif_paths`;
- a different number of chain IDs and files;
- more than 4 files with chain IDs;
- a named chain that is not a protein chain of its file, or that has no residue aligning to the query (checked when the inputs are prepared, naming the file).

#### Important Notes

- The `template_cif_paths` field is **mutually exclusive** with `template_alignment_file_path` - you must use one or the other, not both
- Template structures must be in CIF format; gzip-compressed `.cif.gz` files are supported
- Currently supported for protein chains only
- No release date cutoff applies to template structures given directly

(3-optimizations-for-high-throughput-workflows)=

## 3. Optimizations for High-Throughput Workflows

**Note:** The optimizations described in this section apply to **alignment-based templates**. If you're using {ref}`CIF direct templates <23-cif-direct-templates>`, the workflow is already simplified and these preprocessing steps are not necessary.

For high-throughput use cases with alignment-based templates, where a large number of structures are to be predicted, parsing and downloading template structures can take a significant amount of time, even though each template alignment is prepared once per run and each template structure once per preparation process. A template metadata index of a local PDB mirror, with its structure arrays, removes this work: hits it covers are selected from the index and loaded from their arrays without parsing any structure file.

### 3.1. Template Data Preprocessing

A recommended workflow for providing template data for very large datasets is the following:

1. Compute {ref}`template alignments <311-precomputed-template-alignments>`.
2. [Download the PDB](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/snakemake_msa/download_of3_databases.py) or other template structure dataset locally, as a flat directory of `<pdb_id>.cif` files.
3. Build a {ref}`CCD SQLite <312-ccd-sqlite>` from the matching Chemical Component Dictionary.
4. Build the {ref}`template structure arrays and metadata index <313-template-metadata-index>` from the structures.

This workflow produces a *template metadata index* and *template structure arrays* for on-the-fly data processing that happens concurrently with the model forward pass. Each of these steps are detailed below. The template cache entries and template precache of earlier versions were removed, together with their preprocessing scripts.

(311-precomputed-template-alignments)=

#### 3.1.1. Precomputed Template Alignments

Our template processing pipeline accepts MSAs generated from our {doc}`OF3-style MSA pipeline <precomputed_msa_generation_how_to>` or from other workflows as long as they are in one of the {ref}`expected formats <11-template-aligment-file-format>`.

(312-ccd-sqlite)=

#### 3.1.2. CCD SQLite

Template structures are cleaned with the Chemical Component Dictionary (CCD), and their sequences use the one-letter codes it defines. The [CCD SQLite builder](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/build_ccd_sqlite.py) stores a `components.cif` in one SQLite file that every process reads lazily:

```
python build_ccd_sqlite.py \
    --components-cif <path/to/components.cif> \
    --source-date <YYYY-MM-DD> \
    --output-path <path/to/components.YYYY-MM-DD.sqlite>
```

Use the `components.cif` released with your PDB mirror. Set the output as `dataset_config_kwargs.ccd_file_path` to use it at inference; without it, Biotite's bundled CCD is used.

(313-template-metadata-index)=

#### 3.1.3. Template Structure Arrays and Metadata Index

The [template metadata builder](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/build_template_metadata.py) parses every entry of the mirror once and writes, for each protein chain, its structure array and a record of its release date, chain IDs, sequence and resolved residues:

```
python build_template_metadata.py \
    --mmcif-directory <path/to/pdb_mmcif> \
    --snapshot-date <YYYY-MM-DD> \
    --ccd-file <path/to/components.YYYY-MM-DD.sqlite> \
    --structure-array-directory <path/to/new/template_structure_arrays> \
    --output-path <path/to/template_metadata.YYYY-MM-DD.sqlite> \
    --n-processes 64
```

where `--snapshot-date` is the date the mirror was copied, which must also appear in the index's file name. Neither output may exist yet. Then point the inference run at both:

```yaml
template_preprocessor_settings:
  metadata_path: <path/to/template_metadata.YYYY-MM-DD.sqlite>
  structure_array_directory: <path/to/template_structure_arrays>
```

Hits the index does not cover (e.g. entries released after the snapshot) are still parsed from local structures or downloaded, and kept in a run-local index under the output directory, unless the template date cutoff is on or before the snapshot date: then they are skipped without a download, since every entry released by then is in the index or was left out by its builder. The index and the arrays are only read. To look inside an index, see {ref}`Section 4.3 <43-inspecting-the-template-metadata-index>`.

(32-template-structure-preprocessing)=

### 3.2. Template Structure Preprocessing

One of the main bottlenecks we found in template featurization is the parsing of the template cif files. More on this in the {doc}`template explanatory document <template_explanation>`. You can preprocess template structures into biotite [AtomArrays](https://www.biotite-python.org/latest/apidoc/biotite.structure.AtomArray.html) using our [template structure preprocessing script](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/preprocess_template_structures_of3.py):

```
python preprocess_template_structures_of3.py \
    --runner_yaml <path/to/runner.yml>
```

and runner.yml

```
template_preprocessor_settings:
  moltypes: "protein"
  n_processes: 4
  chunksize: 1
  structure_directory: <path/to/template/structures>
  structure_file_format: "cif"
  structure_array_directory: <path/to/output/structure/arrays>
  ccd_file_path: <optional/path/to/components.sqlite>
```

where a {ref}`CCD SQLite <312-ccd-sqlite>` can be optionally provided if the template structures contain custom ligands or other chemical components. The script writes `<structure_array_directory>/<entry_id>/<entry_id>_<chain_id>.npz` for every chain of the requested molecule types, plus a `chain_id_to_moltype.npz` per entry that maps its chains to molecule types; keep it with the arrays. These arrays have no metadata index; to use a local mirror without parsing at inference, build the arrays and the index together as in {ref}`Section 3.1.3 <313-template-metadata-index>` instead.

(4-template-outputs-of-a-run)=

## 4. Template Outputs of an Inference Run

Before the model runs, an inference run prepares its template inputs once: it checks every template alignment, converts `m8` hit tables into alignments, finds the structures of the hits and records what it found. The files it writes are intermediates, not results, and by default they are removed when the run ends. This section describes where they are, what each one is for and how to read them, which is mostly useful for finding out why a chain did or did not get a template. The {doc}`template explanatory document <template_explanation>` describes the pipeline that reads them.

### 4.1. Where the Files Are, and When They Are Kept

The template files of a run go to its *template output directory*:

- By default, `<output_dir>/openfold3_intermediates/template_data/<run-id>/`, a directory created for, and owned by, this run (see {ref}`Saving MSA outputs <34-saving-msa-outputs>`). When `msa_computation_settings.cleanup_msa_dir` is `true` (the default), it is **removed** when the run finishes or stops on a handled error. A crashed process or node may leave it behind.
- If `template_preprocessor_settings.output_directory` is set, that directory. It is never removed, so set it to keep the files:

```yaml
template_preprocessor_settings:
  output_directory: <path/to/template_outputs>
```

An explicitly set directory can be shared by several runs: downloaded structures and structure arrays written by one run are reused by the next. Each run replaces the `template_metadata.sqlite` and converted alignments of an earlier one, so runs sharing a directory must not run at the same time.

Files are written only when there is something to prepare. The directory stays empty, or is not created, when no chain has template inputs, when every template input is a {ref}`CIF given directly <23-cif-direct-templates>` (those are read at featurization and leave no intermediates), or when the template alignments are `sto`/`a3m` files and the run can neither download structures (`fetch_missing_structures: false`) nor read them from a `structure_directory`.

### 4.2. Layout

```text
<template output directory>/
├── template_structures/
│   └── <pdb_id>.cif                     # structures downloaded from RCSB
├── template_structure_arrays/
│   └── <pdb_id>/
│       └── <pdb_id>_<label_chain>.npz   # one structure array per protein chain
├── template_alignments/
│   └── seq-<hash>.aln-<hash>.a3m        # one alignment per converted .m8 hit table
└── template_metadata.sqlite             # the run-local template metadata index
```

**`template_structures/`**: The mmCIF files downloaded for hits whose structure was not in your `structure_directory` (or in a {ref}`template metadata index <313-template-metadata-index>` with its arrays). Downloads happen only while the inputs are prepared, never while the model runs, and at most `max_prepare_resolves` (200) structures are parsed or downloaded per alignment.

**`template_structure_arrays/`**: Every protein chain of every entry read from an mmCIF file, as a Biotite `AtomArray` saved with `numpy.savez_compressed`. They are written when `preparse_structures` is `true` (the default) or a `structure_array_directory` is configured, and featurization loads templates from them instead of parsing mmCIF files again. Each file is named by the **label** chain ID (`label_asym_id`) of its chain. Unlike the arrays of `preprocess_template_structures_of3.py` (Section 3.2), there is no `chain_id_to_moltype.npz`. A chain that already has an array in `structure_array_directory` is not written again. Load one with `openfold3.core.data.io.structure.atom_array.read_atomarray_from_npz`.

**`template_alignments/`**: The alignments converted from `m8` hit tables ({ref}`Section 1.1.3 <11-template-aligment-file-format>`). This is the alignment the hit filter actually reads for a chain with an `m8` input, so it is the first place to look when such a chain gets unexpected templates. The name is `seq-<SHA-256 of the uppercase query sequence>.aln-<SHA-256 of the hit table's contents>.a3m`; the query sequence is also the file's first record, `>query`, so `grep -l <sequence> template_alignments/*.a3m` finds the file of a chain. Each hit row is named `<pdb_id>_<author chain>/<start>-<end>` with the description `mol:protein length:<N>`, in the hit table's e-value order. Two things differ from the hit table:

- hits whose structure could not be found, or that Kalign could not align, are missing;
- hits are converted only until the hit filter has selected its templates (`n_templates` of them, with the inference default `take_top_k: true`), so the file usually holds only the first rows of the table. A table whose preparation timed out (`preprocess_timeout`) is cut where it stopped.

**`template_metadata.sqlite`**: The run-local template metadata index: one record per protein chain of every entry resolved for this run, in the same format as the index built by `build_template_metadata.py` (Section 3.1.3). The hit filter looks up each hit in it to decide, without opening any structure file, whether the hit is usable and which residues it maps to. Chains that a configured global index (`metadata_path`) already serves with a structure array are not repeated here; the filter reads the global index first, then this one. It is written only if at least one record was built. Section 4.3 describes how to read it.

(43-inspecting-the-template-metadata-index)=

### 4.3. Inspecting the Template Metadata Index

The index is a SQLite file with a single table, `kv (key TEXT PRIMARY KEY, data BLOB NOT NULL)`. The records are packed binary, so a plain `sqlite3` dump is not readable. Use the [template metadata reader](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/dump_template_metadata.py), which decodes them with the same code as the pipeline:

```
python scripts/data_preprocessing/dump_template_metadata.py \
    <template output directory>/template_metadata.sqlite [<pdb_id> ...] \
    [--array-directory <template output directory>/template_structure_arrays] \
    [--summary] [--json] [--limit N]
```

With PDB IDs, only the records of those entries are printed; `--array-directory` adds each chain's structure array path and whether it exists; `--summary` prints only the meta row and the counts; `--json` prints one JSON object per record. The script also works on a global index built by `build_template_metadata.py`, and exits with status 1 if it finds a record without its label pointer or a pointer without its record. Example output:

```
Index: template_metadata.sqlite
meta: {"format": "of3-template-metadata", "letter_table_sha1": null, "schema_version": 1, "snapshot_date": null}
  -> run-local (built at inference)
letters: 0 components with a one-letter code (not X)
rows: 2 records (a/), 2 label pointers (l/)

1abc  auth 'A'  label 'B'
  released 2001-02-03, entity 1, PROTEIN, flags: has_array, has_mmcif
  8 residues, 6 resolved (lowercase: no coordinates)
  mKLVDDAg
...
```

#### 4.3.1. Keys

The table has four kinds of keys:

| Key                         | Value                                                                                                         |
| --------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `meta`                      | JSON: `format` (`"of3-template-metadata"`), `schema_version` (1), `snapshot_date` and `letter_table_sha1`     |
| `letters`                   | JSON: the one-letter code of each chemical component the sequences were built with, codes other than `X` only |
| `a/<pdb_id>/<author chain>` | the record of one protein chain (the primary key)                                                             |
| `l/<pdb_id>/<label chain>`  | the author chain ID of a label chain, as ASCII: a pointer to its `a/` record                                  |

PDB IDs are lowercase; chain IDs are case-sensitive and kept exactly.

`snapshot_date` is `null` in a run-local index: it was built from whatever structures the run found, not from a mirror copied on a known date. A global index has the date of its mirror. `letter_table_sha1` is `null` when the one-letter codes were looked up in the CCD as needed (Biotite's bundled CCD, with no CCD SQLite and no global index); the run then reads the codes from the CCD, not from the `letters` row, which can be incomplete or empty.

#### 4.3.2. Records

A record describes one protein chain. Its fields, in stored order (little-endian):

| Field                           | Type                    | Meaning                                                                                                                                     |
| ------------------------------- | ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| version                         | u8                      | record layout version, 1                                                                                                                    |
| flags                           | u8                      | bit 0: a structure array was written for the chain; bit 1: its mmCIF file was available                                                     |
| release date                    | u32                     | date ordinal (Python `date.toordinal()`) of the entry's earliest revision                                                                   |
| `n_res`                         | u32                     | number of residues in the full chain                                                                                                        |
| entity ID                       | u32                     | the chain's entity                                                                                                                          |
| molecule type                   | u8                      | `MoleculeType` (0 = protein)                                                                                                                |
| label, author ID lengths        | u8, u8                  | byte lengths of the two chain IDs                                                                                                           |
| label chain ID, author chain ID | ASCII                   |                                                                                                                                             |
| sequence                        | `n_res` bytes           | one-letter codes of the **full** chain, resolved or not: residue `i` (0-based) is `label_seq_id` `i + 1`; `X` for components without a code |
| resolved mask                   | `ceil(n_res / 8)` bytes | one bit per residue (`numpy.packbits`), set if any of its atoms has coordinates                                                             |

All records of a run-local index have the mmCIF flag set, since they were built from mmCIF files; the array flag is set only if the chain's array was written or found. To decode a record in Python, use `decode_record` from `openfold3.core.data.io.structure.template_metadata`, or `SQLiteTemplateMetadataIndex(path).get_by_author_chain(pdb_id, chain_id)`.

#### 4.3.3. Author and Label Chain IDs

Every chain has two IDs: the **author** chain ID (`auth_asym_id`), chosen by the depositors, and the **label** chain ID (`label_asym_id`), assigned by the PDB. They often differ (chain `A` of the authors can be label chain `B`), and different parts of the pipeline use different ones:

| Where                                                                                          | Chain ID |
| ---------------------------------------------------------------------------------------------- | -------- |
| hit names in `sto`/`a3m` alignments, and in the converted alignments in `template_alignments/` | author   |
| `a/` record keys                                                                               | author   |
| hit names in `m8` hit tables (column 2)                                                        | label    |
| `template_cif_chain_ids` of CIF direct templates                                               | label    |
| `l/` pointer keys                                                                              | label    |
| structure array files, `<pdb_id>_<label chain>.npz`                                            | label    |

So, to connect a hit row to its structure array:

1. take the PDB ID and **author** chain ID from the row name, e.g. `1abc_A/1-14` → `1abc`, `A`;
2. read the record `a/1abc/A`; it holds the label chain ID, e.g. `B`;
3. the array is `template_structure_arrays/1abc/1abc_B.npz`.

The reader prints both IDs and, with `--array-directory`, the array path of every record. The other way round, from a label chain ID (an `m8` hit or an array file name), the `l/` row gives the author chain ID, and so the record. An entry whose author and label chain IDs are not one-to-one over its polymer chains gets no records at all.

### 4.4. Confirming a Template Reached the Model

The files above show which templates were available and selected. To see the template features the model actually received, set:

```yaml
output_writer_settings:
  write_features: true
```

Each prediction then also writes its input features to `<output_dir>/<query_name>/seed_<seed>/<query_name>_seed_<seed>_batch.pt`, a dictionary of tensors that can be read with `torch.load`. The template features have a template dimension of size `n_templates` (4 by default) and start with `template_`; a slot is empty when its `template_pseudo_beta_mask` is all zeros.
