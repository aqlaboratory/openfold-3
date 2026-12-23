# Copyright 2026 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Protein one-letter codes of CCD components, read from the CCD itself.

A component's letter is its ``_chem_comp.one_letter_code`` with any ``+`` removed,
used only if the component is a peptide (its ``_chem_comp.type`` maps to
``MoleculeType.PROTEIN``) and the letter is a standard protein residue letter.
Everything else reads ``X``: ``?``, multi-letter codes (e.g. chromophores),
non-standard letters (``U``, ``O``) and non-peptide components such as nucleotides.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from hashlib import sha1
from typing import Any

from openfold3.core.data.resources.residues import (
    CHEM_COMP_TYPE_TO_MOLECULE_TYPE,
    PROTEIN_RESTYPE_1TO3,
    STANDARD_PROTEIN_RESIDUES_1,
    MoleculeType,
)

# comp_id -> letter, holding only entries that are not "X"; lookups default to "X"
OneLetterTable = Mapping[str, str]

UNKNOWN_LETTER = "X"

_PROTEIN_LETTERS = frozenset(STANDARD_PROTEIN_RESIDUES_1) - {UNKNOWN_LETTER}


def _chem_comp_item(chem_comp: Any, column: str) -> str | None:
    """Returns one value of the chem_comp category, or None if absent or masked."""
    if column not in chem_comp:
        return None
    col = chem_comp[column]
    if col.mask is not None and col.mask.array[0] != 0:
        return None
    return str(col.as_item())


def component_one_letter(block: Any) -> str:
    """The standard protein letter of a CCD block (``block[category][column]``), or
    "X"."""
    try:
        chem_comp = block["chem_comp"]
    except KeyError:
        return UNKNOWN_LETTER

    chem_comp_type = _chem_comp_item(chem_comp, "type")
    if chem_comp_type is None:
        return UNKNOWN_LETTER
    molecule_type = CHEM_COMP_TYPE_TO_MOLECULE_TYPE.get(chem_comp_type.strip().upper())
    if molecule_type != MoleculeType.PROTEIN:
        return UNKNOWN_LETTER

    letter = _chem_comp_item(chem_comp, "one_letter_code")
    if letter is None:
        return UNKNOWN_LETTER
    # "+" is an allowed character of _chem_comp.one_letter_code
    letter = letter.replace("+", "").strip()

    return letter if letter in _PROTEIN_LETTERS else UNKNOWN_LETTER


def letter_table_sha1(table: Mapping[str, str]) -> str:
    """Content hash of a one-letter table, independent of its order."""
    return sha1(
        json.dumps(sorted(table.items()), separators=(",", ":")).encode()
    ).hexdigest()


def one_letter_to_parent_res_name3(c: str) -> str:
    """Three-letter standard residue of a one-letter code ("X" and others -> UNK)."""
    return PROTEIN_RESTYPE_1TO3.get(c, "UNK")


class LazyOneLetterTable(Mapping[str, str]):
    """One-letter table derived per component from a CCD on first lookup.

    For a CCD without a stored table (e.g. biotite's bundled CCD). Lookups follow
    ``OneLetterTable``: components whose letter is "X", and components missing from
    the CCD, are absent. Iteration and ``len`` cover the components looked up so far
    whose letter is not "X", so ``dict(table)`` gives the entries derived so far.
    """

    def __init__(self, ccd: Any) -> None:
        self._ccd = ccd
        self._memo: dict[str, str] = {}

    def _letter(self, comp_id: str) -> str:
        letter = self._memo.get(comp_id)
        if letter is None:
            try:
                block = self._ccd[comp_id]
            except KeyError:
                letter = UNKNOWN_LETTER
            else:
                letter = component_one_letter(block)
            self._memo[comp_id] = letter
        return letter

    def __getitem__(self, comp_id: str) -> str:
        letter = self._letter(comp_id)
        if letter == UNKNOWN_LETTER:
            raise KeyError(comp_id)
        return letter

    def __contains__(self, comp_id: object) -> bool:
        return isinstance(comp_id, str) and self._letter(comp_id) != UNKNOWN_LETTER

    def __iter__(self) -> Iterator[str]:
        return iter(
            sorted(c for c, letter in self._memo.items() if letter != UNKNOWN_LETTER)
        )

    def __len__(self) -> int:
        return sum(1 for letter in self._memo.values() if letter != UNKNOWN_LETTER)
