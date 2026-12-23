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

"""Realignment of a template hit's residues onto its structure's sequence.

A hit row of a template alignment covers residues ``start..end`` of the seqres entry
the search was run against. The template structure's sequence normally contains that
span unchanged; when it does not (the entry was remediated after the seqres was
written, or residues differ), the hit's residues are aligned to the whole structure
sequence with Kalign.
"""

import numpy as np

from openfold3.core.data.tools.kalign import run_kalign

_GAP = ord("-")


class TemplateMappingError(Exception):
    """The hit row cannot be mapped onto its template structure."""


def _residue_positions(aligned_row: str, residues: bytes, what: str) -> np.ndarray:
    """Whether each column of a Kalign row holds a residue, checked against the
    input: the row must hold as many residues as the input sequence."""
    is_residue: np.ndarray = (
        np.frombuffer(aligned_row.encode("ascii"), dtype=np.uint8) != _GAP
    )
    if int(is_residue.sum()) != len(residues):
        raise TemplateMappingError(
            f"kalign returned {int(is_residue.sum())} {what} residues for "
            f"{len(residues)} input residues"
        )
    return is_residue


def realign_hit_to_structure(
    hit_residues: bytes, structure_sequence: bytes
) -> np.ndarray:
    """0-based ``(hit index, structure index)`` pairs of a Kalign alignment of a
    hit's residues to the whole structure sequence (both ASCII).

    Every column with a residue on both sides is a pair, whatever the letters; the
    pairs may be empty. Kalign is told the sequences are protein, so a hit of
    nucleotide-like letters is not aligned as DNA.

    Raises:
        TemplateMappingError: if Kalign fails or changes a row's residue count.
    """
    try:
        aligned_hit, aligned_structure = run_kalign(
            [hit_residues.decode("ascii"), structure_sequence.decode("ascii")]
        )
    except Exception as err:
        raise TemplateMappingError(f"kalign failed: {err}") from err
    in_hit = _residue_positions(aligned_hit, hit_residues, "hit")
    in_structure = _residue_positions(
        aligned_structure, structure_sequence, "structure"
    )
    paired = in_hit & in_structure
    hit_index = np.cumsum(in_hit, dtype=np.int64) - 1
    structure_index = np.cumsum(in_structure, dtype=np.int64) - 1
    return np.stack([hit_index[paired], structure_index[paired]], axis=1)
