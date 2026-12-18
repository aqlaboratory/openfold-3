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

"""Tests for the CCD one-letter table."""

from pathlib import Path

import pytest
from biotite.structure.io.pdbx import CIFFile

from openfold3.core.data.primitives.structure.component import BiotiteCCDWrapper
from openfold3.core.data.resources.ccd_one_letter import (
    UNKNOWN_LETTER,
    LazyOneLetterTable,
    component_one_letter,
    letter_table_sha1,
    one_letter_to_parent_res_name3,
)
from openfold3.core.data.resources.residues import PROTEIN_RESTYPE_1TO3

CCD_EXCERPT = Path(__file__).parents[3] / "test_data" / "ccd" / "components.excerpt.cif"

STANDARD_20 = {res3: res1 for res1, res3 in PROTEIN_RESTYPE_1TO3.items() if res1 != "X"}


def _block(comp_id, chem_comp_type, one_letter_code):
    """A minimal CCD block with a chem_comp category."""
    text = (
        f"data_{comp_id}\n"
        "#\n"
        f"_chem_comp.id               {comp_id}\n"
        f'_chem_comp.type             "{chem_comp_type}"\n'
        f"_chem_comp.one_letter_code  {one_letter_code}\n"
        "#\n"
    )
    return CIFFile.deserialize(text)[comp_id]


def _table(items) -> dict[str, str]:
    """The one-letter table of ``(comp_id, block)`` items, as the CCD SQLite holds
    it: only letters other than X."""
    return dict(
        sorted(
            (comp_id, letter)
            for comp_id, block in items
            if (letter := component_one_letter(block)) != UNKNOWN_LETTER
        )
    )


@pytest.fixture(scope="module")
def excerpt_ccd():
    return CIFFile.read(CCD_EXCERPT)


@pytest.fixture(scope="module")
def excerpt_table(excerpt_ccd):
    return _table(excerpt_ccd.items())


class TestLetterRule:
    def test_standard_residues_read_their_own_letter(self, excerpt_table):
        for res3, res1 in STANDARD_20.items():
            assert excerpt_table[res3] == res1

    @pytest.mark.parametrize(
        ("comp_id", "letter"), [("MSE", "M"), ("SEP", "S"), ("PCA", "Q")]
    )
    def test_modified_residues_read_the_ccd_letter(
        self, excerpt_table, comp_id, letter
    ):
        assert excerpt_table[comp_id] == letter

    @pytest.mark.parametrize(
        "comp_id",
        [
            "CRO",  # multi-letter code (TYG)
            "SEC",  # non-standard letter U
            "UNK",  # X
            "DA",  # DNA component with letter A
            "HOH",  # non-polymer, "?"
        ],
    )
    def test_components_without_a_standard_protein_letter_are_absent(
        self, excerpt_table, excerpt_ccd, comp_id
    ):
        assert comp_id not in excerpt_table
        assert component_one_letter(excerpt_ccd[comp_id]) == "X"

    @pytest.mark.parametrize(
        ("chem_comp_type", "one_letter_code", "expected"),
        [
            ("L-peptide linking", "A", "A"),  # type matched case-insensitively
            ("L-PEPTIDE LINKING", "K+", "K"),  # '+' is stripped
            ("NON-POLYMER", "A", "X"),
        ],
    )
    def test_synthetic_components(self, chem_comp_type, one_letter_code, expected):
        block = _block("ZZT", chem_comp_type, one_letter_code)
        assert component_one_letter(block) == expected


class TestParentResidue:
    @pytest.mark.parametrize(
        ("letter", "res3"),
        [("M", "MET"), ("Q", "GLN"), ("X", "UNK"), ("U", "UNK"), ("", "UNK")],
    )
    def test_letters(self, letter, res3):
        assert one_letter_to_parent_res_name3(letter) == res3


def test_letter_table_sha1_depends_on_the_letters_only():
    table = {"AAA": "A", "BBB": "G"}
    assert letter_table_sha1(dict(reversed(table.items()))) == letter_table_sha1(table)
    assert letter_table_sha1({"AAA": "A", "BBB": "S"}) != letter_table_sha1(table)


class TestLazyOneLetterTable:
    def test_matches_the_built_table(self, excerpt_ccd, excerpt_table):
        lazy = LazyOneLetterTable(excerpt_ccd)
        for comp_id in excerpt_ccd:
            assert lazy.get(comp_id, "X") == excerpt_table.get(comp_id, "X")
        assert dict(lazy) == excerpt_table

    def test_lookup_semantics(self, excerpt_ccd):
        lazy = LazyOneLetterTable(excerpt_ccd)
        assert lazy["MSE"] == "M"
        assert "CRO" not in lazy
        with pytest.raises(KeyError):
            lazy["ZZZ"]
        assert lazy.get("ZZZ", "X") == "X"

    def test_over_biotite_ccd(self, excerpt_table):
        lazy = LazyOneLetterTable(BiotiteCCDWrapper())
        for comp_id in ["ALA", "MSE", "SEP", "PCA", "CRO", "SEC", "DA", "HOH"]:
            assert lazy.get(comp_id, "X") == excerpt_table.get(comp_id, "X")
