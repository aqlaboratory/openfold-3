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

Written by `regenerate_pairs.py`, which stood in this directory and ran the
parsers over the inputs. It was removed with those parsers in

```
1d098fb30fe9bc6019d852b1bb7d2fa642a5bcbb
test: remove the parity fixture's regenerator with the parsers it runs
```

That commit's parent is the last one from which these files can be rebuilt.
