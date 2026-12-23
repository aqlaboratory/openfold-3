# Understanding Template Handling

This document explains how OpenFold3 turns template inputs into template features: which hits become templates, why, and where the data comes from. For how to provide template inputs and configure a run, see the {doc}`template how-to guide <template_how_to>`.

A *template* is a known structure of a protein chain similar to a query chain. The model receives, for each protein query chain, up to `n_templates` (4) template slots, each holding the coordinates and residue types of template residues paired with query residues. Everything below is about deciding which template chains fill those slots and which residues pair with which.

## 1. Two Routes to a Template

A protein chain gets its templates from one of two inputs, never both:

- **A template alignment** (`template_alignment_file_path` at inference; the dataset's template alignments in training): a list of hits from a sequence search of the query against the PDB's sequences. Each hit names a PDB chain and the residues aligned to the query. Templates are selected from the hits by the **hit filter** (Section 3), and their structures are looked up through a **template metadata index** (Section 4).
- **Template structures given directly** (`template_cif_paths`, inference only): mmCIF files whose chains are aligned to the query with Kalign. This route skips the hit filter and the metadata index entirely (Section 7).

The rest of this document describes the alignment route unless it says otherwise.

## 2. The Pipeline at a Glance

For one query chain with a template alignment:

1. **Preparation** (inference only, once per run, before the model runs). The alignments are checked, `m8` hit tables are converted into alignments, and the structures of hits not covered by a configured metadata index are found, downloaded if needed, and recorded in a run-local metadata index. See {ref}`Template outputs of an inference run <4-template-outputs-of-a-run>` for the files this writes.
2. **Selection** (per sample, in the data loader). The hit filter walks the hit rows in file order and keeps up to `max_hits` usable, distinct hits, each with a map from query residues to template residues.
3. **Draw**. `n_templates` of the selected hits are put in the slots: the first ones at inference, a random number of random ones in training.
4. **Loading**. The structure of each drawn template chain is loaded, from its structure array if there is one, else from its mmCIF file.
5. **Featurization**. The template residues paired with the (cropped) query residues give the template features.

```{mermaid}
flowchart TD
    A["Template alignment<br/>(sto / a3m, or m8 at inference)"] --> P
    P["1. Preparation (inference only)<br/>convert m8, resolve structures,<br/>write run-local metadata index"] --> S
    I[("Template metadata index<br/>global and run-local")] -.-> S
    S["2. Selection: hit filter<br/>up to max_hits usable, distinct hits"] --> D
    D["3. Draw<br/>n_templates slots"] --> L
    T[("Structure arrays / mmCIF files")] -.-> L
    L["4. Loading<br/>drawn template chains only"] --> F
    F["5. Featurization<br/>template features of the query residues"]
```

Steps 2 to 5 run while the model trains or predicts, so they are designed to read as little as possible: the hit filter decides everything from the alignment and the metadata index, and only the structures of the templates actually used are ever loaded.

## 3. Selecting Hits: the Hit Filter

### 3.1. What a Hit Row Says

Template alignments are hmmsearch/hmmalign output against `pdb_seqres.txt`, the sequences of all PDB polymer chains (see {ref}`template alignment formats <11-template-aligment-file-format>`). A hit row such as

```
>2xyz_B/50-62 mol:protein length:180
MK-LVVDDAGQKFT
```

says: residues 50 to 62 of the full sequence of chain `B` (an **author** chain ID) of entry `2xyz`, a protein chain of 180 residues, align to the query as shown. Upper-case letters pair a template residue with a query residue, `-` marks a query residue without a template residue, and lower-case letters are template residues inserted between query residues.

### 3.2. The Checks

Each row is rejected for the first check it fails, in this order. The checks are grouped in stages, cheapest first, and a row is only taken as far as needed:

| Stage    | Reject reason     | Rejected when                                                                              | Setting                                          |
| -------- | ----------------- | ------------------------------------------------------------------------------------------ | ------------------------------------------------ |
| row      | `malformed_row`   | the alignment reader flagged the row                                                       |                                                  |
| row      | `bad_description` | the name is not `<pdb>_<chain>/<start>-<end>`, or there is no `length:` token              |                                                  |
| row      | `non_protein`     | the `mol:` tag is not `protein` (rows without one are kept)                                |                                                  |
| row      | `length_mismatch` | the row's residue count is not `end - start + 1`                                           |                                                  |
| row      | `too_short`       | the hit has fewer residues than the minimum                                                | `filter.min_hit_length` (10)                     |
| row      | `subsequence`     | the hit's residues are an exact substring of the query covering more than a fraction of it | `filter.max_subsequence_ratio` (0.95)            |
| metadata | `no_metadata`     | the metadata index has no record of the chain                                              |                                                  |
| metadata | `no_structure`    | the record's structure cannot be loaded here                                               |                                                  |
| (date)   |                   | the chain was released after the cutoff: skipped, not rejected                             | `max_release_date`, `min_release_date_diff_days` |
| mapping  | `mapping_error`   | the hit cannot be mapped onto the structure's sequence                                     |                                                  |
| mapping  | `not_valid`       | no mapped template residue is resolved, or fewer than a fraction are                       | `filter.min_resolved_fraction` (0.10)            |
| mapping  | `low_coverage`    | the hit maps at most a fraction of the query residues                                      | `filter.min_align_ratio` (0.1)                   |
| any      | `row_error`       | an unexpected error while evaluating the row (logged once per alignment)                   |                                                  |

Settings are under `template.` of each dataset (`dataset_config_kwargs.template` at inference); a setting set to `null` disables its check, except `min_resolved_fraction`. A bad row is only ever rejected: it never makes the whole alignment unusable.

The release date check comes after the metadata lookup, which provides the date, and before the mapping, so a hit too new for this sample is never mapped. Its other results are kept, since the same alignment can be read again with another cutoff (e.g. for another training query).

Finally, a hit is **skipped as a duplicate** if its template residues, written at the query positions they map to, are identical to those of a hit selected before. Hits on identical chains of a homomer, or on the same protein in several entries, therefore usually fill one slot rather than several.

### 3.3. Reading Only What Is Needed

Alignments can hold thousands of hits, and most samples need only a few templates. The filter reads the first 256 rows, then twice as many rows each time it needs more, and stops as soon as it has `max_hits` hits. What it learned about each row is kept per data loader worker, so a second sample with the same alignment continues from there instead of starting over.

### 3.4. Mapping Query Residues to Template Residues

The alignment pairs query residues with residues of the hit's *seqres* sequence. The template features need structure residues, and the two sequences do not always agree: an entry can have been re-processed since `pdb_seqres.txt` was written, or its residues numbered differently.

So each hit is checked against the full sequence of its structure chain, which the metadata record holds. If the hit's residues are found at positions `start..end` of that sequence, or the seqres length in the `length:` token equals the structure sequence length, the pairs are used as they are, shifted by `start - 1`. Otherwise the hit's residues are realigned to the structure's sequence with Kalign, and query residues whose template residue has no counterpart in the structure are dropped. A realignment that fails rejects the hit (`mapping_error`).

The result, for every selected hit, is a map of `(query residue, template residue)` pairs, both numbered from 1 (`label_seq_id`).

## 4. The Template Metadata Index

### 4.1. Why It Exists

Every check of the mapping stage needs facts about the template's *structure*: when it was released, its full sequence, which of its residues have coordinates. Reading them from the mmCIF file means parsing and cleaning a structure, which takes far longer than everything else the filter does, and the filter may have to look at dozens of hits to find a few usable ones. Earlier versions of OpenFold3 avoided this by precomputing a template cache per query offline.

The metadata index makes these facts a lookup instead. It is built once from a PDB mirror (`build_template_metadata.py`, see {ref}`Section 3.1.3 of the how-to <313-template-metadata-index>`) and holds one small record per protein chain: release date, chain IDs, entity, full one-letter sequence and a bit per residue saying whether it is resolved. With it, the filter decides which hits are usable and how they map without opening a single structure file. Only the few templates finally drawn are loaded.

At inference, hits that a configured index does not cover are resolved during preparation and written to a run-local index with the same format. Its layout and how to read it are described in {ref}`Inspecting the template metadata index <43-inspecting-the-template-metadata-index>`.

### 4.2. What Makes a Record

A record describes a chain *as the template pipeline sees it*: after parsing and cleaning, with one residue per residue ID. The rules are:

- one record per protein chain, with exactly one author chain ID, entity and molecule type;
- residue IDs are contiguous, 1 to N, and the sequence covers all of them, resolved or not;
- where a residue ID has alternative residues, the one the parser keeps;
- one-letter codes come from the Chemical Component Dictionary, `X` for components without one;
- a residue is resolved if any of its kept atoms has coordinates;
- an entry gets records only if its author and label chain IDs are one-to-one over all its polymer chains.

### 4.3. Author and Label Chain IDs

Every PDB chain has an **author** chain ID, chosen by the depositors, and a **label** chain ID, assigned by the PDB; they often differ. `pdb_seqres.txt`, and therefore every hmmsearch hit row, uses author chain IDs, so records are keyed by author chain. Structure arrays are written per label chain, the unit the parser produces, and so are named by label chain. Each record holds both IDs, and the index keeps a pointer from every label chain to its author chain for inputs named by label chain (`m8` hit tables, CIF direct chain IDs). The last rule of Section 4.2 is what makes these two keys interchangeable.

## 5. From Selected Hits to Features

### 5.1. The Draw

The selected hits of a chain (at most `max_hits`, 20 by default) are its candidates. With `take_top_k` (the default at inference), the first `n_templates` candidates fill the slots, in alignment order. Without it (the default in training), a number `j` is drawn uniformly from `0` to the number of candidates, and `min(j, n_templates)` candidates are drawn at random, so training samples see anywhere from no templates to a full set. Copies of the same entity share one draw, and so get the same templates in the same slots.

In training, the cutoff of each sample is the earlier of `max_release_date` and the query structure's release date minus `min_release_date_diff_days` (60 days for the PDB datasets), so a structure is never trained with templates released after it. At inference no cutoff applies unless `max_release_date` is set.

### 5.2. Loading and Featurizing

Each drawn template is loaded as the one chain it names: from `<pdb_id>/<pdb_id>_<label chain>.npz` in a structure array directory if there is one, else from the entry's mmCIF file. At inference, a per-worker cache (`template.cache.template_chain_cache_max_bytes`, 512 MiB) keeps loaded chains, since every seed and diffusion sample of a query uses the same templates.

The residue map is then restricted to the query residues present in the sample (in training, the crop), and for each paired residue the features are taken from the template: its residue type, the coordinates of its backbone N, CA and C atoms and of its pseudo-beta atom (CB, or CA for glycine), and masks marking which of these are resolved. Query residues without a template residue, and empty slots, get gap residue types and zero masks.

Before featurization, the query chain's residues are compared with the alignment's query sequence. A chain whose residues do not match gets no templates, with a warning, since its residue map would pair the wrong residues.

## 6. Structure Sources in Training and at Inference

|                     | Training                                                                                                                              | Inference                                                                                         |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| Template alignments | per alignment representative, from a store or a directory; `sto`/`a3m` only                                                           | per chain, in the query; `sto`, `a3m` or `m8`                                                     |
| Metadata index      | required, built by `build_template_metadata.py`                                                                                       | optional global index, plus a run-local one built during preparation                              |
| Structures          | one source per run: structure arrays (`template_structure_array_directory`) or a local mmCIF mirror (`template_structures_directory`) | the global index's arrays, then the run's arrays, then your `structure_directory`, then downloads |
| Draw                | random, `take_top_k: false`                                                                                                           | first `n_templates`, `take_top_k: true`                                                           |
| Date cutoff         | per dataset, relative to the query structure                                                                                          | none by default                                                                                   |
| Downloads           | never                                                                                                                                 | only during preparation, if `fetch_missing_structures`                                            |

Training never converts `m8` hit tables: converting means realigning every hit with Kalign, which is affordable once per run at inference but not on every training sample.

## 7. Template Structures Given Directly

When a chain lists `template_cif_paths`, its templates come from those files alone, without an alignment, a metadata index or the hit filter. Each file is parsed, and either its best protein chain is chosen by sequence identity times coverage of the query after a Kalign alignment (kept if at least `cif_direct_min_score`), or the chain named in `template_cif_chain_ids` is used as is. The Kalign alignment provides the residue map.

Since the hit filter is not involved, none of its checks apply: there is no release date cutoff, no resolved-fraction or coverage check and no duplicate removal. Four files of the same homomer fill all four slots with near-identical templates; naming a different chain of each file with `template_cif_chain_ids` avoids that. See {ref}`CIF direct templates <23-cif-direct-templates>` for usage.

## 8. When a Chain Gets No Templates

A chain can end up with no or fewer templates for reasons that are not errors. The run's log has a warning for most of the ones that concern a whole alignment:

- the alignment was computed for another sequence (its query row differs from the chain's sequence), or cannot be read;
- an `m8` hit table gave no usable hits (`No templates from hit table ...`);
- preparation of an alignment hit `preprocess_timeout`, keeping only the templates found until then;
- the chain's residues do not match its alignment's query.

Rejections of individual hits are not logged one by one. To see what the filter had to work with, keep the template output directory and look at the converted alignments and the run-local metadata index, as described in {ref}`Template outputs of an inference run <4-template-outputs-of-a-run>`: a hit whose entry has no record in either index was rejected as `no_metadata`, and a record's resolved residues show whether `not_valid` was likely.
