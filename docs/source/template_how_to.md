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

The chain IDs in column 2 are read as **author** chain IDs (`auth_asym_id`), as in the hit tables of the Colabfold server and the hit names of `sto` and `a3m` files; the template metadata index maps each to the label chain ID of the structure it holds. Hit tables saved by earlier versions of OpenFold3 need care, see {ref}`Reusing older M8 files <114-reusing-older-m8-files>`.

Since `m8` files contain no alignments, each hit's chain sequence is taken from its structure and aligned to the query with Kalign when the inference inputs are prepared. The result is written as an alignment under `<output_directory>/template_alignments/` and used from then on; the query file and the logged query set keep the `.m8` path. With an explicitly set `output_directory`, the converted alignments are kept after the run; the default template directory, which an inference run creates for itself, is removed after the run when `cleanup_msa_dir` is `true` (see {ref}`Saving MSA outputs <34-saving-msa-outputs>`).

(114-reusing-older-m8-files)=

#### 1.1.4. Reusing older M8 files

**Breaking change.** When earlier versions of OpenFold3 saved the template hits of the Colabfold server as `colabfold_template.m8`, they renamed the chains in column 2 from author to **label** chain IDs. These files are now read by author chain ID, like any other `m8` file. For example, the heavy chain of `1fdl` is author chain `H` and label chain `B`:

```
102	1fdl_H	1.000	218	0	0	1	218	1	218	4.740E-70	237	218M     # now
102	1fdl_B	1.000	218	0	0	1	218	1	218	4.740E-70	237	218M     # earlier versions
```

You are affected if you pass such a file as `template_alignment_file_path`, e.g. by running again from a query file saved by an earlier version. A run that queries the Colabfold server itself, and `m8` files taken directly from Colabfold, are not affected.

OpenFold3 checks for this when the inference inputs are prepared. It compares the sequence identity stated in each hit it reads with the identity to the chain of that author chain ID, and to the chain of that label chain ID. If more hits fit only the label chain ID than only the author chain ID, the run stops with an error that names the file:

```
ValueError: These .m8 template hit tables name label chain IDs, but .m8 files are read by author chain ID:
  /path/to/colabfold_template.m8 (e.g. 1fdl_B is author chain H)
```

To fix it, query the Colabfold server again, or remove `template_alignment_file_path` from the chain to run without its templates.

The check has two limits:

- **Chains with the same sequence**, such as the copies in a homomer, cannot be told apart. The template is then another copy of the same protein, whose conformation may differ slightly.
- **Gapped hits in files with 12 columns** do not hold their alignment, so only the existence of the chain ID is checked. The files saved by OpenFold3 have the alignment in column 13.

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

#### Why a Chain Got No Templates

While the inference inputs are prepared, one message is logged for each template alignment and query sequence. If the alignment has hits but none of them can be used, it is a warning:

```
No templates for chains A, B of query my_query: none of the 37 hits could be used.
  Alignment: /path/to/colabfold_template.m8
  Source: ColabFold search in this run; hits aligned to the query by OpenFold3 with Kalign
  Dropped: 21 structure file unavailable (no_structure), 12 released after 2021-09-30, 4 too short (too_short)
```

`Source` is either the ColabFold search of this run or a file given in the query; the hit table of an earlier ColabFold search, reused through `template_alignment_file_path`, is a file given in the query. It also tells whether OpenFold3 aligned any hits itself with Kalign.

A `Problem` line is added, also as a warning, if the file could not be used or the search did not finish: the alignment was made for another query sequence, the file cannot be read or is broken partway, or the search ran out of time (`preprocess_timeout`). An unexpected error is logged with its traceback.

If templates are selected and there was no problem, the same message is logged at the `INFO` level, with the number of selected templates.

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

Hits the index does not cover (e.g. entries released after the snapshot) are still parsed from local structures or downloaded, and kept in a run-local index under the output directory, unless the template date cutoff is on or before the snapshot date: then they are skipped without a download, since every entry released by then is in the index or was left out by its builder. The index and the arrays are only read.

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
