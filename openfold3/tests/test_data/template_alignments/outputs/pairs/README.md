# Residue pairs of the replaced template parsers

What `StoParser` (`openfold3/core/data/io/sequence/template.py`) produced for the
Stockholm files in `../../inputs`, as plain integer arrays: per hit, the 1-based
`(query residue, template residue)` pairs of its `idx_map`, with the gapped
alignment columns dropped, under the hit's `<pdb_id>_<label chain>` key.

`test_old_parser_parity.py` reads them to check that the alignment readers and
`query_to_hit_mapping` pair the same residues as those parsers did. They are
arrays rather than the parsers' own pickled objects so that they can be read once
the parsers are gone.

| File                         | Input                        |
| ---------------------------- | ---------------------------- |
| `sto_hmmalign.npz`           | `sto_hmmalign.sto`           |
| `sto_hmmsearch_same_seq.npz` | `sto_hmmsearch_same_seq.sto` |
| `sto_hmmsearch_diff_seq.npz` | `sto_hmmsearch_diff_seq.sto` |

## Provenance

Written by `regenerate_pairs.py` in this directory, which runs the parsers over
the inputs. It can only run while those parsers exist.
