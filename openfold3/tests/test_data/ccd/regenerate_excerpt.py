"""Rebuild components.excerpt.cif from a full wwPDB CCD.

Not collected by pytest. Run from the repository root:

    python openfold3/tests/test_data/ccd/regenerate_excerpt.py \
        <components.cif(.gz)> <download date YYYY-MM-DD>

Copies the data blocks of COMPONENTS verbatim, sorted by ID, under a header naming
the source file and its sha256.
"""

import argparse
import gzip
import hashlib
from pathlib import Path

# The components of the test mmCIFs the template tests parse (1ubq, 1kd8, 2q2k,
# 5kc1, the 1fdl template structures), except ions and ligands that the
# protein-only template path never looks up; plus components for the one-letter
# code rules (test_ccd_one_letter.py)
COMPONENTS = [
    # Standard amino acids
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    # DNA (2q2k), with the modified nucleotide 5IU
    "DA", "DC", "DG", "DT", "5IU",
    # Non-polymers: water, acetyl cap (1kd8), HEPES (2q2k)
    "HOH", "ACE", "EPE",
    # One-letter rules: parent letters (MSE, SEP, PCA), multi-letter (CRO),
    # non-standard letter (SEC), X (UNK)
    "MSE", "SEP", "PCA", "CRO", "SEC", "UNK",
]  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="components.cif or .cif.gz")
    parser.add_argument("date", help="download date of the source")
    args = parser.parse_args()

    wanted = set(COMPONENTS)
    blocks: dict[str, list[str]] = {}
    block = None
    opener = gzip.open if args.source.suffix == ".gz" else open
    with opener(args.source, "rt") as f:
        for line in f:
            if line.startswith("data_"):
                comp_id = line[5:].strip()
                block = blocks.setdefault(comp_id, []) if comp_id in wanted else None
            if block is not None:
                block.append(line)
    missing = wanted - blocks.keys()
    if missing:
        raise SystemExit(f"not in {args.source}: {sorted(missing)}")

    sha256 = hashlib.sha256(args.source.read_bytes()).hexdigest()
    header = (
        f"# Excerpt of {args.source.name}, downloaded {args.date}, sha256 {sha256}\n"
    )
    out = Path(__file__).parent / "components.excerpt.cif"
    out.write_text(header + "".join("".join(blocks[c]) for c in sorted(blocks)))


if __name__ == "__main__":
    main()
