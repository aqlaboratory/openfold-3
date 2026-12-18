"""Rebuild the residue pairs the replaced template parsers produced.

Not collected by pytest. Run from the repository root while
``io/sequence/template.py`` still exists:

    python openfold3/tests/test_data/template_alignments/outputs/pairs/regenerate_pairs.py

Writes one ``<stem>.npz`` per Stockholm input next to this script: the 1-based
``(query residue, template residue)`` pairs of each hit's ``idx_map``, gapped
columns dropped, keyed by ``<pdb_id>_<label chain>``. Plain integer arrays, so
that the parity tests outlive the parsers that produced them.
"""

from pathlib import Path
from typing import Any

import numpy as np

from openfold3.core.data.io.sequence.template import StoParser

#: The query of every file of the fixture: 7cnw chain A (253 residues)
QUERY_SEQUENCE = (
    "MLNSFKLSLQYILPKLWLTRLAGWGASKRAGWLTKLVIDLFVKYYKVDMKEAQKPDTASYRTFNEFFVRPLRDEVRPIDTDPNVLV"
    "MPADGVISQLGKIEEDKILQAKGHNYSLEALLAGNYLMADLFRNGTFVTTYLSPRDYHRVHMPCNGILREMIYVPGDLFSVNHLTA"
    "QNVPNLFARNERVICLFDTEFGPMAQILVGATIVGSIETVWAGTITPPREGIIKRWTWPAGENDGSVALLKGQEMGRFKLG"
)

OUT_DIR = Path(__file__).parent
INPUTS = OUT_DIR.parents[1] / "inputs"
#: Input file -> the row the readers take as the query row, which is not a hit.
#: The hmmsearch files have none: their first row is a hit of the searched sequence.
QUERY_ROW = {
    "sto_hmmalign.sto": "7cnw_A",
    "sto_hmmsearch_same_seq.sto": None,
    "sto_hmmsearch_diff_seq.sto": None,
}


def pairs(template_data) -> np.ndarray:
    """The 1-based (query, template) pairs of one parsed hit."""
    query_positions = np.asarray(template_data.query_aln_pos)
    template_positions = np.asarray(template_data.aln_pos)
    aligned = (query_positions >= 1) & (template_positions >= 1)
    return np.stack(
        [query_positions[aligned], template_positions[aligned]], axis=1
    ).astype(np.int64)


def main() -> None:
    for name, query_row in QUERY_ROW.items():
        parser = StoParser(max_sequences=5)
        templates = parser((INPUTS / name).read_text(), QUERY_SEQUENCE)
        # dict[str, Any], as in msa_helpers: numpy types savez's **kwds against
        # both allow_pickle and the arrays, so a narrower value type is rejected
        hits: dict[str, Any] = {
            f"{t.entry_id}_{t.chain_id}": pairs(t)
            for t in templates.values()
            if f"{t.entry_id}_{t.chain_id}" != query_row
        }
        np.savez(OUT_DIR / f"{Path(name).stem}.npz", **hits)
        print(f"{name}: {', '.join(hits)}")


if __name__ == "__main__":
    main()
