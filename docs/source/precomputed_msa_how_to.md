# Precomputed MSA Use in the OpenFold3 Inference Pipeline

In this document, we intend to provide a guide on how to format and organize precomputed multiple sequence alignments (MSAs) and how to provide settings for the OpenFold3 inference pipeline to use these MSAs correctly for creating MSA features for OpenFold3. Use this guide if you already generated MSAs using your own or our internal OF3-style pipeline. If you have yet to generate MSAs and would like to use our workflow, refer to our {doc}`MSA Generation Guide <precomputed_msa_generation_how_to>`. If you need further clarifications on how some of the MSA components of our inference pipeline work, refer to {doc}`this explanatory document <precomputed_msa_explanation>`.

The main steps detailed in this guide are:

1. {ref}`Providing the MSAs in the expected format <1-precomputed-msa-files>`
2. {ref}`Organizing the MSAs in the expected directory structure <2-precomputed-msa-directory-structure-and-file-name-conventions>`
3. {ref}`Preparsing MSAs into NPZ format <3-preparsing-raw-msas-into-npz-format>`
4. {ref}`Adding the MSA file/directory paths to the inference query json <4-specifying-paths-in-the-inference-query-file>`
5. {ref}`Updating the MSA pipeline settings <5-modifying-msa-settings-for-custom-precomputed-msas>`

If the pipeline rejects your MSAs or warns about them, see {ref}`Troubleshooting <6-troubleshooting-precomputed-msas>`.

IMPORTANT:

*Using your own MSAs generated with a custom workflow*:

- Steps 1, 2, 4, 5 are required, step 3 is optional, but recommended if your dataset is large or redundant in the number of unique sequences.
- Make sure to **consult steps 1 and 2 beforehand**, especially if your use case requires the computation of a large number of alignments. This is to ensure that your MSAs are generated in the expected format, with the expected filenames and are organized in the expected directory structure.

*Using our OF3-style MSA generation pipeline*:

- Only step 4 is required, step 3 is optional, but recommended if your dataset is large or redundant in the number of unique sequences.

(1-precomputed-msa-files)=

## 1. Precomputed MSA Files

In the OF3 inference pipeline, we differentiate between two types of MSAs:

1. **main MSAs**
   - regular alignments directly returned by popular alignment tools
   - used to provide features for every protein and RNA chain
2. **paired MSAs**
   - alignments whose rows are arranged based on species information relative to other chains' alignments in a specific bioassembly
   - by default, computed from designated main MSAs on-the-fly and only for complexes with at least two unique protein chains
   - if precomputed, can be provided explicitly for protein and RNA chains

Refer to the {ref}`MSA Input Components <1-msa-input-feature-components>` section for further details.

(msa-how-to-general-msa-file-format)=

### 1.1. General MSA File Format

MSAs generated with a custom workflow should follow the same format as that of the files output by our {doc}`snakemake MSA generation pipeline <precomputed_msa_generation_how_to>`. Both main and precomputed paired MSA files

- can be in either `a3m` or `sto` format
- need to have one multiple sequence alignment per file per chain
- need to have the query sequence (the protein or RNA sequence for which the structure is to be predicted) as the first sequence in the MSA

The first sequence is checked against the sequence of the chain the MSA is used for. It must have the same length, and it may differ by a single residue or in at most 10% of residues, which allows reusing the MSA of a wild-type sequence for its point mutants. Such differences are reported with a warning; larger ones are an error. `X` (and `N` for RNA) matches any residue, and for RNA `T` matches `U`.

<details>
<summary>Example `a3m` for PDB entry 5k36 protein chain B ...</summary>
<pre><code>
>5k36_B
GPDHMSRLEIYSPEGLRLDGRRWNELRRFESSINTHPHAADGSSYMEQGNNKIITLVKGPKEPRLKSQMDTSKALLNVSVNITKFSKFERSKSSHKNERRVLEIQTSLVRMFEKNVMLNIYPRTVIDIEIHVLEQDGGIMGSLINGITLALIDAGISMFDYISGISVGLYDTTPLLDTNSLEENAMSTVTLGVVGKSEKLSLLLVEDKIPLDRLENVLAIGIAGAHRVRDLMDEELRKHAQKRVSNASAR
>tr|D5G6D5|D5G6D5_TUBMM
---NRPSSHLHKPSSLPSTSHSFlKKLENVPLRNPLTRRPPhRRPSYVEHGNTKVICSVNGPIEPRAASARNSERATVTVDVCFAAFSGTDRKKRG-KSDKRVLEMQSALSRTFATTLLTTLHPRSEVHISLHILSQDGSILATCVNAATLALVDAGVPMSDYVTACTVASYTNpdesgEPLLDMSSAEEMDLPGITLATVGRSDKISLLQLETKVRLERLEGMLAVGIDGCGKIRQLLDGVIREHGNKMARMGAL-
>MGYP001248485810
---TMSRFDFYNSQGLRIDGRRNYELKNFESSLTTTSNFNnfsrnsqSNTTYLQMGQNKILVNIDGPKEPtnANRSRIDQDKAVLDININVTKFSKVNRQVST-NSnnlpDKQTQEWEFEIQKLFEKIIILETYPKSVINVSVTVLQQDGGILASIINCVSIALMNNSIQVYDIVSACSVGIVDQkHYLLDLNHLEEQFLTSGTIAIIGNSSlqniedaNVCLLSLKDIFPLDLLDGFMMIGIKGCNTLKEIMVKQVKDMNINKLIEIQ--
>SAMEA103904984:k141_247917_5
---AGGRIEFLSPEGLRVDGRRPNELRSYRAQLAVIPQA-DGSALFSLGNTTVIATVYGPRDNNNHNSSNTECSINTkIHAAAFSSTTGDRRKagSS-NTDRRLQDWSETVSHTISGVLLHDLFPRTSLDIFVEVLSADGAVLAASINAVSLALVDAGVPMRDPVVALQGVIIREHLLLDGNRLEERAGAPTTLAFTPRNGKIVGVMVDPKYPQHRFQDVCTMLQPHSESVFAHLDSEVirprLKHLYSMLK-----
... rest of the sequences ...
</code></pre>
</details>

<details>
<summary>Example `sto` for PDB entry 5k36 protein chain B ...</summary>
<pre><code>
# STOCKHOLM 1.0

#=GS MGYP003365344427/1-246 DE [subseq from] FL=1
#=GS MGYP003366480418/1-243 DE [subseq from] FL=1
#=GS MGYP002782847914/1-245 DE [subseq from] FL=1
#=GS MGYP001343290792/1-246 DE [subseq from] FL=1
#=GS MGYP003180110455/28-272 DE [subseq from] FL=1
... rest of the annotation field ...

5k36_2|B|B|PROTEIN GPDHMSRLEIYSP-EG-L-RLDG-RR-W-NE-LR--RF--E------SS-I-N--T---------H--------P-------H-----------A--------A------D-------GSSYMEQGN-N-K---I---I---T--L--V--------K------G----P--K--E-----P----R-----L----K--
MGYP003365344427/1-246 ----MSRLEIYSP-EG-L-RLDG-RR-W-NE-LR--RF--E------TS-I-N--T---------H--------P-------H-----------A--------A------D-------GSSYLEQGN-N-K---I---I---T--L--V--------K------G----P--K--E-----P----R-----L----K--
MGYP003366480418/1-243 ----MSRLEIYSP-EG-L-RLDG-RR-W-NE-LR--RF--E------SS-I-N--T---------H--------P-------H-----------A--------S------D-------GSSYLEQGN-N-K---I---I---T--L--V--------K------G----P--K--E-----P----N-----L----R--
MGYP002782847914/1-245 ----MSRVEIYSP-EG-L-RLDG-RR-W-NE-LR--RF--E------SA-I-N--T---------H--------P-------H-----------A--------A------D-------GSSYLEQGN-N-K---V---I---T--L--V--------K------G----P--K--E-----P----T-----L----K--
MGYP001343290792/1-246 ----MSRLEIYSP-EG-L-RLDG-RR-W-NE-LR--RF--E------CS-I-N--T---------H--------S-------H-----------A--------A------D-------GSSYLEQGN-N-K---V---I---T--L--V--------K------G----P--Q--E-----P----S-----S----R--
MGYP003180110455/28-272 ----MSRLEIYSP-EG-L-RLDG-RR-W-NE-LR--RF--D------CS-I-N--T---------H--------P-------N-----------A--------A------D-------GSSYLEQGN-N-K---I---I---T--L--V--------N------G----P--Q--E-----P----A-----L----R--
... rest of the sequences ...
</code></pre>

</details>

<details>
<summary>Example `sto` for PDB entry 7oxa RNA chain A ...</summary>
<pre><code>
# STOCKHOLM 1.0

#=GS 7oxa_A AC 7oxa_A

#=GS 7oxa_A DE 7oxa_A

7oxa_A .GGGGCCACUAGGGACAGGAUGUUUUAGAGCUAGAAAUAGCAAGUUAAAAUAAGGCUAGUCCGUUAUCAACUUGAAAAAGUG
BA000034.2/1153816-1153905/22-68 c-----------------------------------AUAGCAAGUUAAAAUAAGGCUAGUCCGUUAUCAACUUGAAAAAGUG
#=GR BA000034.2/1153816-1153905/22-68 PP 8...................................689****************************************986
CP003068.1/774585-774496/23-68 .-----------------------------------AUAGCAAGUUAAAAUAAGGCUAGUCCGUUAUCAACUUGAAAAAGUG
#=GR CP003068.1/774585-774496/23-68 PP ....................................589****************************************986
AP011114.1/1173965-1174054/23-68 g------------------------------------UAGCAAGUUAAAAUAAGGCUAGUCCGUUAUCAACUUGAAAAAGUG
#=GR AP011114.1/1173965-1174054/23-68 PP 7....................................689***************************************986
#=GC PP_cons ....................................6799***************************************986
#=GC RF .xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
//
</code></pre>

</details>

### 1.2. Providing Species Information for Online Pairing

Certain main MSAs can be designated to be used for cross-chain pairing in heteromeric protein complexes (see `msas_to_pair` {ref}`here <5-modifying-msa-settings-for-custom-precomputed-msas>`). In addition to the formatting requirements above, these MSA files need to have sequence headers for all sequences **except the first sequence** in the following format:

```
<str><sep><str><sep><str><sep><species_id><sep><str><sep><str>
```

where

- `<sep>` can be any of `|`, `_`, `/`, `:`, or `-`
- `<str>` can be any arbitrary string **not containing** the above delimiters - these fields are not used by our pairing algorithm
- `<species_id>` is the species-specific identifier - this can also be any arbitrary string as long as sequences that come from identical species have the exact same string identifier values across all alignments

So an `a3m` example with most minimal headers that looks like this

```
>query
GDPHMACNFQFPEIAYPGKLICP...
>|||HUMAN||
----LEAITATL-VGTV-RC---...
>|||HUMAN||
----LEAITATL-VGTV-RC---...
>|||7227||
----LEAITATL-VGTV-RC---...
>|||7227||
----LEAITATL-VGTV-RC---...
```

is parsed to associate the first two aligned sequences with the species identified by `HUMAN` and the last two with `7227`. See the {ref}`Online Pairing <3-online-msa-pairing>` section in the precomputed MSA explanatory document for more information on how pairing is done in the inference pipeline on-the-fly.

(2-precomputed-msa-directory-structure-and-file-name-conventions)=

## 2. Precomputed MSA Directory Structure and File Name Conventions

The MSA inference pipeline expects

1. the MSA files for each chain to be separated into **per-chain directories** (or, once preparsed, one `.npz` file per chain). The names of these directories and `.npz` files can be arbitrary strings and may repeat across chains, for example `chain_1/target/` and `chain_2/target/`: each chain uses the files its own query entry points to.
2. the MSA files generated by searching the query sequence against specific databases should have the **same filenames across chain-level directories**. The file name without its extension (or the array name inside an `.npz` file) tells the pipeline which database an alignment comes from, and so which settings apply to it. The names can be arbitrary strings but need to be provided in the `runner.yml` if different from the OF3-style MSA file names as specified [here](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/config/dataset_config_components.py#L77) and [here](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/config/dataset_config_components.py#L92). Files with other names are ignored with a warning, and a chain with no usable file is an error. See {ref}`Modifying MSA Settings <5-modifying-msa-settings-for-custom-precomputed-msas>` below.

For example, if you have alignments for 3 distinct protein chains each with alignments generated using MGnify, Uniprot and a custom sequence database, the directory structure and filenames should look like below. Note that for all chains the MGnify alignments, for example, are all named identically as `mgnify_hits.a3m`.

```
alignments/
├── example_chain_A/
│   ├── mgnify_hits.a3m
│   ├── uniprot_hits.a3m
│   └── custom_database_hits.a3m
├── example_chain_B/
│   ├── mgnify_hits.a3m
│   ├── uniprot_hits.a3m
│   └── custom_database_hits.a3m
└── example_chain_C/
    ├── mgnify_hits.a3m
    ├── uniprot_hits.a3m
    └── custom_database_hits.a3m
```

(21-chains-with-identical-sequences)=

### 2.1. Chains with Identical Sequences

Chains with the same molecule type and sequence share one MSA. The simplest way to give them one is to list all their chain IDs in a single chain entry, for example `"chain_ids": ["A", "B"]` for a homodimer. If you list them in separate entries instead, give every entry the same MSA paths:

- if the entries point at different MSA files, only the files of the first entry are used, and a warning names the files that are ignored.
- an entry without MSA paths gets no MSA features, even if another entry with the same sequence has them; a warning names that entry.

(3-preparsing-raw-msas-into-npz-format)=

## 3. Preparsing Raw MSAs into NPZ Format

For main MSAs, we provide support for preparsing MSA files from `a3m` and `sto` into `npz` numpy array format. This optional step reduces overall MSA parsing and processing times in the inference pipeline for large batch jobs with redundant sets of sequences as well as the disk space required to store these MSAs (see {ref}`this <5-preparsing-raw-msas-into-npz-format>` section for details). The preparsed, compressed MSA files can be generated from raw MSA data with the directory and file structure specified above using [this preparsing script](https://github.com/aqlaboratory/openfold-3/blob/main/scripts/data_preprocessing/preparse_alignments_of3.py).

Here is an example use, as used in the OF3 training, with all the datasets ingested

```bash
python ./scripts/data_preprocessing/preparse_alignments_of3.py \
    --alignments_directory msa-raw/some-input-dir/ \
    --alignment_array_directory msa-cache/some-output-dir/ \
    --num_workers 1 \
    --max_seq_counts '{"uniprot_hits": 50000, "uniref90_hits": 10000, "cfdb_hits": 100000000, "mgnify_hits": 5000, "rfam_hits": 10000, "rnacentral_hits": 10000, "nucleotide_collection_hits": 10000}'
```

Here is a minimal example for testing, only looking at UniRef90 (small and runnable locally)

```bash
python ./scripts/data_preprocessing/preparse_alignments_of3.py \
    --alignments_directory msa-raw/some-input-dir/ \
    --alignment_array_directory msa-cache/some-output-dir/ \
    --num_workers 1 \
    --max_seq_counts '{"uniref90_hits":1024}'
```

Each alignment is stored in the `.npz` file under the name of the file it was parsed from, for example `uniprot_hits`, and the naming conventions of {ref}`Section 2 <2-precomputed-msa-directory-structure-and-file-name-conventions>` apply to these names as well.

Output for the example above should look like this

```
preparsed_alignments/
├── example_chain_A.npz
├── example_chain_B.npz
└── example_chain_C.npz
```

(4-specifying-paths-in-the-inference-query-file)=

## 4. Specifying Paths in the Inference Query File

The data pipeline needs to know which MSA to use for which chain. This information is provided by specifying the {ref}`paths to the MSAs <31-protein-chains>` for each chain in the inference query json file. There are 3 equivalent ways of specifying these paths.

### 4.1. Direct File Paths

You can list the paths for all alignments for each chain. For our example of 3 chains with MGnify, Uniprot and custom database MSAs, you would specify the main_msa_paths as follows:

<details>
<summary>List of file paths example ...</summary>
<pre><code>
{
    "queries": {
        "example_query": {
            "chains": [
                {
                    "molecule_type": "protein",
                    "chain_ids": "A",
                    "sequence": "GCTLSAEDKAAVERSKMIDRNLREDGEKAAREVKLLLLGAGESGKSTIVKQMKIIHEAGYSEEECKQYKAVVYSNTIQSIIAIIRAMGRLKIDFGDAARADDARQLFVLAGAAEEGFMTAELAGVIKRLWKDSGVQACFNRSREYQLNDSAAYYLNDLDRIAQPNYIPTQQDVLRTRVKTTGIVETHFTFKDLHFKMFDVGAQRSERKKWIHCFEGVTAIIFCVALSDYDLVLAEDEEMNRMHESMKLFDSICNNKWFTDTSIILFLNKKDLFEEKIKKSPLTICYPEYAGSNTYEEAAAYIQCQFEDLNKRKDTKEIYTHFTCATDTKNVQFVFDAVTDVIIKNNLKDCGLF",
                    "main_msa_file_paths": [
                        "alignments/example_chain_A/mgnify_hits.a3m",
                        "alignments/example_chain_A/uniprot_hits.a3m",
                        "alignments/example_chain_A/custom_database_hits.a3m",
                    ]
                },
                {
                    "molecule_type": "protein",
                    "chain_ids": "B",
                    "sequence": "MSELDQLRQEAEQLKNQIRDARKACADATLSQITNNIDPVGRIQMRTRRTLRGHLAKIYAMHWGTDSRLLVSASQDGKLIIWDSYTTNKVHAIPLRSSWVMTCAYAPSGNYVACGGLDNICSIYNLKTREGNVRVSRELAGHTGYLSCCRFLDDNQIVTSSGDTTCALWDIETGQQTTTFTGHTGDVMSLSLAPDTRLFVSGACDASAKLWDVREGMCRQTFTGHESDINAICFFPNGNAFATGSDDATCRLFDLRADQELMTYSHDNIICGITSVSFSKSGRLLLAGYDDFNCNVWDALKADRAGVLAGHDNRVSCLGVTDDGMAVATGSWDSFLKIWN",
                    "main_msa_file_paths": [
                        "alignments/example_chain_B/mgnify_hits.a3m",
                        "alignments/example_chain_B/uniprot_hits.a3m",
                        "alignments/example_chain_B/custom_database_hits.a3m",
                    ]
                },
                {
                    "molecule_type": "protein",
                    "chain_ids": "C",
                    "sequence": "MASNNTASIAQARKLVEQLKMEANIDRIKVSKAAADLMAYCEAHAKEDPLLTPVPASENPFREKKFFSAIL",
                    "main_msa_file_paths": [
                        "alignments/example_chain_C/mgnify_hits.a3m",
                        "alignments/example_chain_C/uniprot_hits.a3m",
                        "alignments/example_chain_C/custom_database_hits.a3m",
                    ]
                },
            ],
        }
    }
}
</code></pre>
</details>

### 4.2. Folder Containing Alignments per Chain

You may also pass in the chain-level directory containing the alignments relevant to the chain. In this case, the contents of the directory should still contain individual files as above.

<details>
<summary>Directory path example ...</summary>
<pre><code>
{
    "queries": {
        "example_query": {
            "chains": [
                {
                    "molecule_type": "protein",
                    "chain_ids": "A",
                    "sequence": "GCTLSAEDKAAVERSKMIDRNLREDGEKAAREVKLLLLGAGESGKSTIVKQMKIIHEAGYSEEECKQYKAVVYSNTIQSIIAIIRAMGRLKIDFGDAARADDARQLFVLAGAAEEGFMTAELAGVIKRLWKDSGVQACFNRSREYQLNDSAAYYLNDLDRIAQPNYIPTQQDVLRTRVKTTGIVETHFTFKDLHFKMFDVGAQRSERKKWIHCFEGVTAIIFCVALSDYDLVLAEDEEMNRMHESMKLFDSICNNKWFTDTSIILFLNKKDLFEEKIKKSPLTICYPEYAGSNTYEEAAAYIQCQFEDLNKRKDTKEIYTHFTCATDTKNVQFVFDAVTDVIIKNNLKDCGLF",
                    "main_msa_file_paths": "alignments/example_chain_A"
                },
                {
                    "molecule_type": "protein",
                    "chain_ids": "B",
                    "sequence": "MSELDQLRQEAEQLKNQIRDARKACADATLSQITNNIDPVGRIQMRTRRTLRGHLAKIYAMHWGTDSRLLVSASQDGKLIIWDSYTTNKVHAIPLRSSWVMTCAYAPSGNYVACGGLDNICSIYNLKTREGNVRVSRELAGHTGYLSCCRFLDDNQIVTSSGDTTCALWDIETGQQTTTFTGHTGDVMSLSLAPDTRLFVSGACDASAKLWDVREGMCRQTFTGHESDINAICFFPNGNAFATGSDDATCRLFDLRADQELMTYSHDNIICGITSVSFSKSGRLLLAGYDDFNCNVWDALKADRAGVLAGHDNRVSCLGVTDDGMAVATGSWDSFLKIWN",
                    "main_msa_file_paths": "alignments/example_chain_B"
                },
                {
                    "molecule_type": "protein",
                    "chain_ids": "C",
                    "sequence": "MASNNTASIAQARKLVEQLKMEANIDRIKVSKAAADLMAYCEAHAKEDPLLTPVPASENPFREKKFFSAIL",
                    "main_msa_file_paths": "alignments/example_chain_C"
                },
            ],
        }
    }
}
</code></pre>
</details>

### 4.3. Preparsed NPZ File Containing Contents of All Alignment Files

If you opted to preparse the raw alignment files into NPZ files, you should specify the NPZ file paths in the query json file.

<details>
<summary>NPZ file example ...</summary>
<pre><code>
{
    "queries": {
        "example_query": {
            "chains": [
                {
                    "molecule_type": "protein",
                    "chain_ids": "A",
                    "sequence": "GCTLSAEDKAAVERSKMIDRNLREDGEKAAREVKLLLLGAGESGKSTIVKQMKIIHEAGYSEEECKQYKAVVYSNTIQSIIAIIRAMGRLKIDFGDAARADDARQLFVLAGAAEEGFMTAELAGVIKRLWKDSGVQACFNRSREYQLNDSAAYYLNDLDRIAQPNYIPTQQDVLRTRVKTTGIVETHFTFKDLHFKMFDVGAQRSERKKWIHCFEGVTAIIFCVALSDYDLVLAEDEEMNRMHESMKLFDSICNNKWFTDTSIILFLNKKDLFEEKIKKSPLTICYPEYAGSNTYEEAAAYIQCQFEDLNKRKDTKEIYTHFTCATDTKNVQFVFDAVTDVIIKNNLKDCGLF",
                    "main_msa_file_paths": "preparsed_alignments/example_chain_A.npz"
                },
                {
                    "molecule_type": "protein",
                    "chain_ids": "B",
                    "sequence": "MSELDQLRQEAEQLKNQIRDARKACADATLSQITNNIDPVGRIQMRTRRTLRGHLAKIYAMHWGTDSRLLVSASQDGKLIIWDSYTTNKVHAIPLRSSWVMTCAYAPSGNYVACGGLDNICSIYNLKTREGNVRVSRELAGHTGYLSCCRFLDDNQIVTSSGDTTCALWDIETGQQTTTFTGHTGDVMSLSLAPDTRLFVSGACDASAKLWDVREGMCRQTFTGHESDINAICFFPNGNAFATGSDDATCRLFDLRADQELMTYSHDNIICGITSVSFSKSGRLLLAGYDDFNCNVWDALKADRAGVLAGHDNRVSCLGVTDDGMAVATGSWDSFLKIWN",
                    "main_msa_file_paths": "preparsed_alignments/example_chain_B.npz"
                },
                {
                    "molecule_type": "protein",
                    "chain_ids": "C",
                    "sequence": "MASNNTASIAQARKLVEQLKMEANIDRIKVSKAAADLMAYCEAHAKEDPLLTPVPASENPFREKKFFSAIL",
                    "main_msa_file_paths": "preparsed_alignments/example_chain_C.npz"
                },
            ],
        }
    }
}
</code></pre>
</details>

### 4.4. Pre-Paired MSAs in the Inference Query

If you want to use your own pre-paired MSAs, perhaps pre-paired using a custom pairing algorithm, you can specify paths using any of the previous three methods to the per-chain paired MSAs using the `paired_msa_file_paths` field in your input query json file.

Pre-paired MSAs follow the same conventions as main MSAs: each file starts with the chain's query sequence, and files are selected by name, here from the `paired_msa_order` setting (default: `colabfold_paired`). The paired MSAs of all chains in a query must have the same number of rows, since row *i* of each is paired with row *i* of the others. Chains with pre-paired MSAs still need main MSAs.

(5-modifying-msa-settings-for-custom-precomputed-msas)=

## 5. Modifying MSA Settings for Custom Precomputed MSAs

In the inference pipeline, we use the [`MSASettings`](https://github.com/aqlaboratory/openfold-3/blob/main/openfold3/projects/of3_all_atom/config/dataset_config_components.py#L32) class to control MSA processing and featurization. You can update it using the dataset_config_kwargs section in the `runner.yml`. Updates to `MSASettings` via the `runner.yml` **overwrite the corresponding default fields**; in particular, `max_seq_counts` replaces the whole default dictionary, so list every MSA file to be parsed. The MSASettings do **not** need to be updated when using OF3-style protein MSAs.

For our running example of 3 chains with alignments stored under `uniprot_hits`, `mgnify_hits` and `custom_database_hits` files, an `MSASettings` update via the `runner.yml` could look like this (refer to the {ref}`main inference document <33-customized-inference-settings-using-runneryml>` for more details):

```
dataset_config_kwargs:
  msa:
    max_seq_counts:
      uniprot_hits: 50000
      mgnify_hits: 5000
      custom_database_hits: 10000
    msas_to_pair: ["uniprot_hits"]
    aln_order:
      - uniprot_hits
      - mgnify_hits
      - custom_database_hits
```

Where `max_seq_counts` specifies the maximum number of sequences to use from each file, `msas_to_pair` specifies which files to use for online pairing and `aln_order` instructs the pipeline to vertically concatenate the MSAs in the order `uniprot_hits`-`mgnify_hits`-`custom_database_hits` from top to bottom. Refer to the {ref}`Precomputed MSA Explanation Document <2-msasettings-reference>` for further details on modifying MSASettings.

The `runner.yml` can then be passed as a command line argument to `run_openfold.py`:

```
python run_openfold.py predict \
--query_json query_precomputed_full_path.json \
--use_msa_server=False \
--inference_ckpt_path=of3_v14_79-32000_converted.ckpt.pt \
--output_dir=precomputed_prediction_output/ \
--runner_yaml=inference_precomputed.yml
```

(6-troubleshooting-precomputed-msas)=

## 6. Troubleshooting

The pipeline checks the MSA files of each chain before using them, and stops with an error, or warns, if something looks wrong. All errors found in a query are listed together in one error starting with `Invalid MSAs in query <query name>:`. The table below lists the messages, quoted by how they begin.

| Message                                                                                                         | Kind    | Meaning and fix                                                                                                                                                                                                                                                                       |
| --------------------------------------------------------------------------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `None of the alignments in the main MSA files ... can be used as a main MSA`                                    | Error   | None of the chain's files (or `.npz` arrays) is named in `aln_order`, or, for `.sto`/`.a3m` files, also in `max_seq_counts`. The message lists the names found. Rename the files, or add the names to the {ref}`MSA settings <5-modifying-msa-settings-for-custom-precomputed-msas>`. |
| `None of the alignments in the main MSA files ... is read, but these chains' query sequence is taken from them` | Error   | Main MSAs are turned off (`use_main_msas: false`), but a chain's query sequence still comes from its main MSA files, and none of them is read. Name at least one of them in `max_seq_counts`, or rename it to a name that is.                                                         |
| ... `are only used as named in msas_to_pair`                                                                    | Error   | The chain only has alignments used for species pairing, such as `uniprot_hits`, which are not part of the main MSA by default. Add an alignment named in `aln_order`, or add the name to `aln_order`.                                                                                 |
| `None of the alignments in the paired MSA files ... can be used as a paired MSA`                                | Error   | None of the chain's pre-paired files is named in `paired_msa_order`.                                                                                                                                                                                                                  |
| `The first row of an MSA must be the sequence of the chain it is used for`                                      | Error   | An MSA starts with a sequence of a different length than the chain's, or differs from it in more than one residue and more than 10% of residues. Usually a chain points at another chain's files. All such MSAs in the query are listed at once.                                      |
| `Ignoring alignments in ...`                                                                                    | Warning | Some files are not used, for example `hmm_output.sto` in a directory of search results. Harmless if intended; otherwise rename the files or add the names to the MSA settings.                                                                                                        |
| `Protein chain(s) ... have no main MSA alignment named in msas_to_pair`                                         | Warning | In a complex of different proteins, these chains have no alignment with species information, so they get no species-paired MSA rows.                                                                                                                                                  |
| `The query rows of MSAs for chain(s) ... differ from the chain's sequence`                                      | Warning | An MSA of a closely related sequence is used, for example the wild-type MSA for a point mutant. The differing residues are listed.                                                                                                                                                    |
| `Chains ... have the same sequence but different main` (or `paired`) `MSA files`                                | Warning | See {ref}`Chains with Identical Sequences <21-chains-with-identical-sequences>`.                                                                                                                                                                                                      |
| `Expected MSA file for chain ..., but no MSA files found`                                                       | Warning | The chain has no MSA paths and gets no MSA features. If another chain with the same sequence has MSA files, the message names it.                                                                                                                                                     |
