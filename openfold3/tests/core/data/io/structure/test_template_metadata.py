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

"""Tests for the template metadata records, index readers and writer."""

import dataclasses
import json
import os
import pickle
import sqlite3
from collections.abc import Iterator
from datetime import date

import numpy as np
import pytest
from biotite.structure.io.pdbx import CIFFile

from openfold3.core.data.io.structure import template_metadata as tm
from openfold3.core.data.io.structure.ccd_sqlite import SQLiteCCD
from openfold3.core.data.io.structure.cif import parse_mmcif
from openfold3.core.data.io.structure.template_metadata import (
    ChainRuleError,
    DictTemplateMetadataIndex,
    OverlayTemplateMetadataIndex,
    SQLiteTemplateMetadataIndex,
    TemplateMetadataInfo,
    TemplateMetadataVersionError,
    build_entry_metadata_from_arrays,
    build_entry_metadata_from_cif,
    check_template_metadata_index,
    release_date_from_cif,
    structure_available,
    write_template_metadata_sqlite,
)
from openfold3.core.data.primitives.caches import sqlite_kv
from openfold3.core.data.primitives.structure.component import BiotiteCCDWrapper
from openfold3.core.data.primitives.structure.template import (
    clean_template_atom_array,
)
from openfold3.tests.utils.template_helpers import (
    STANDARD_LETTERS,
    SyntheticChain,
    SyntheticResidue,
    ccd_sqlite_without,
    make_metadata,
    metadata_sqlite,
    write_synthetic_mmcif,
)

BUILD_SCRIPT = "build_template_metadata.py"


def _records_equal(a, b) -> bool:
    return (
        a is not None
        and b is not None
        and a.pdb_id == b.pdb_id
        and tm.encode_record(a) == tm.encode_record(b)
    )


@pytest.fixture
def ccd(template_ccd_sqlite) -> Iterator[SQLiteCCD]:
    ccd = SQLiteCCD(template_ccd_sqlite)
    yield ccd
    ccd.close()


def _round_trip_records() -> list:
    rng = np.random.default_rng(0)
    records = []
    letters = "ACDEFGHIKLMNPQRSTVWYX"
    flags = [(True, True), (True, False), (False, True), (False, False)]
    chain_ids = [("A", "B"), ("AAA", "b"), ("x", "x"), ("BC1", "c2"), ("A", "A")]
    for i, n_res in enumerate((1, 7, 8, 9, 5000)):
        auth, label = chain_ids[i]
        has_array, has_mmcif = flags[i % 4]
        records.append(
            make_metadata(
                f"{i}abc",
                auth,
                label,
                "".join(rng.choice(list(letters), size=n_res)),
                resolved=rng.random(n_res) < 0.7,
                release_date=date(1990 + i, 1 + i, 2 + i),
                has_array=has_array,
                has_mmcif=has_mmcif,
                entity_id=i + 1,
            )
        )
    return records


# ---------------------------------------------------------------------------
# Layout, round trip, lookups, meta row
# ---------------------------------------------------------------------------


def test_index_round_trip(tmp_path):
    records = _round_trip_records()
    path = metadata_sqlite(tmp_path, records)

    with sqlite3.connect(path) as conn:
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        assert [row[0] for row in tables] == ["kv"]
        assert conn.execute("PRAGMA page_size").fetchone()[0] == 4096
        keys = {row[0] for row in conn.execute("SELECT key FROM kv")}
        (pointer,) = conn.execute(
            "SELECT data FROM kv WHERE key = ?", ("l/1abc/b",)
        ).fetchone()
    expected_keys = {"meta", "letters"}
    for r in records:
        expected_keys |= {f"a/{r.pdb_id}/{r.auth_chain_id}"}
        expected_keys |= {f"l/{r.pdb_id}/{r.label_chain_id}"}
    assert keys == expected_keys
    assert pointer == b"AAA"

    index = SQLiteTemplateMetadataIndex(path)
    for record in records:
        got = index.get_by_author_chain(record.pdb_id, record.auth_chain_id)
        assert _records_equal(got, record)
        assert got.resolved.dtype == bool
        assert not got.resolved.flags.writeable
        assert got.n_res == record.n_res
        assert got.sequence_bytes == record.sequence.encode()
    # PDB IDs are case-insensitive, chain IDs exact; a label gives its author record
    assert _records_equal(index.get_by_label_chain("1ABC", "b"), records[1])
    assert index.get_by_label_chain("1abc", "B") is None
    assert index.get_by_label_chain("1abc", "AAA") is None
    assert index.get_by_author_chain("1abc", "aaa") is None
    assert index.get_by_author_chain("9zzz", "A") is None
    assert index.letters == STANDARD_LETTERS


def test_meta_row_round_trip(tmp_path):
    info = TemplateMetadataInfo(
        snapshot_date=date(2026, 10, 15), letter_table_sha1="f" * 40
    )
    path = tmp_path / "index.sqlite"
    records = [make_metadata("1abc", "A", "A", "MK")]
    write_template_metadata_sqlite(records, path, info=info, letters=STANDARD_LETTERS)
    got = SQLiteTemplateMetadataIndex(path).info
    assert got == info
    assert got.format == "of3-template-metadata"
    assert got.schema_version == 1
    assert json.loads(info.to_json())["snapshot_date"] == "2026-10-15"

    run_local = metadata_sqlite(
        tmp_path, records, name="run.sqlite", letter_table_sha1=None
    )
    run_local_info = SQLiteTemplateMetadataIndex(run_local).info
    assert run_local_info.snapshot_date is None
    assert run_local_info.letter_table_sha1 is None


def test_pickle_carries_paths_only(tmp_path):
    path = metadata_sqlite(tmp_path, _round_trip_records())
    index = SQLiteTemplateMetadataIndex(path)
    index.get_by_author_chain("1abc", "AAA")
    data = pickle.dumps(index)
    assert len(data) < 10_000
    assert b"Connection" not in data
    clone = pickle.loads(data)
    assert clone.get_by_author_chain("1abc", "AAA") is not None


def test_missing_file_raises_os_error(tmp_path):
    # An OSError propagates from the hit filter instead of becoming cached rejects
    index = SQLiteTemplateMetadataIndex(tmp_path / "template_metadata.sqlite")
    with pytest.raises(FileNotFoundError):
        index.get_by_author_chain("1abc", "A")
    metadata_sqlite(tmp_path, [make_metadata("1abc", "A", "A", "MK")])
    assert index.get_by_author_chain("1abc", "A") is not None


# ---------------------------------------------------------------------------
# Overlay and structure modes
# ---------------------------------------------------------------------------


def test_overlay_prefers_available_structures():
    global_no_structure = make_metadata(
        "1abc", "A", "A", "MK", has_array=False, has_mmcif=False
    )
    global_ok = make_metadata("1abd", "A", "A", "MK")
    run_local = make_metadata("1abc", "A", "A", "MK")
    only_local = make_metadata("1abe", "B", "C", "MKV")
    first = DictTemplateMetadataIndex(
        [global_no_structure, global_ok],
        info=TemplateMetadataInfo(),
        letters=STANDARD_LETTERS,
    )
    second = DictTemplateMetadataIndex(
        [run_local, only_local], info=TemplateMetadataInfo(), letters={}
    )

    overlay = OverlayTemplateMetadataIndex(
        first, second, prefer=lambda md: structure_available(md, None)
    )
    assert overlay.get_by_author_chain("1abc", "A") is run_local
    assert overlay.get_by_author_chain("1abd", "A") is global_ok
    assert overlay.get_by_label_chain("1abe", "C") is only_local
    assert overlay.get_by_author_chain("1abf", "A") is None
    # Without prefer, the first record wins
    assert (
        OverlayTemplateMetadataIndex(first, second).get_by_author_chain("1abc", "A")
        is global_no_structure
    )


def test_structure_available():
    records = [
        make_metadata("1abc", "A", "A", "M", has_array=has_array, has_mmcif=has_mmcif)
        for has_array, has_mmcif in [(True, True), (True, False), (False, True)]
    ]
    assert [structure_available(r, "arrays") for r in records] == [True, True, False]
    assert [structure_available(r, "cif") for r in records] == [True, False, True]
    neither = make_metadata("1abc", "A", "A", "M", has_array=False, has_mmcif=False)
    assert [structure_available(r, None) for r in [*records, neither]] == [
        True,
        True,
        True,
        False,
    ]


# ---------------------------------------------------------------------------
# Compatibility check
# ---------------------------------------------------------------------------


@pytest.fixture
def index_with_ccd_letters(tmp_path, ccd):
    """An index built with the session CCD's letters."""
    return metadata_sqlite(
        tmp_path,
        [make_metadata("1abc", "A", "A", "MK")],
        letters=ccd.letters,
        snapshot_date=date(2026, 1, 1),
    )


def _check(path, **kwargs):
    defaults = dict(mode="arrays", template_file_format="npz", ccd=None)
    return check_template_metadata_index(path, **{**defaults, **kwargs})


def test_check_accepts_matching_configurations(index_with_ccd_letters, ccd):
    path = index_with_ccd_letters
    info = _check(path, ccd=ccd)
    assert info.snapshot_date == date(2026, 1, 1)
    _check(path, mode="cif", ccd=ccd)
    _check(path, mode=None, ccd=ccd)
    # Checked and closed: workers open their own connections
    assert (os.getpid(), os.path.realpath(path)) not in sqlite_kv._CONNECTIONS


@pytest.mark.parametrize("case", ["missing", "format"])
def test_check_rejects_unusable_files(tmp_path, case):
    path = tmp_path / "index.sqlite"
    if case == "format":
        metadata_sqlite(tmp_path, [], name=path.name, format="other-format")
    with pytest.raises(TemplateMetadataVersionError, match=BUILD_SCRIPT):
        _check(path, mode=None)


def test_check_rejects_letter_table_mismatch(tmp_path, ccd):
    path = metadata_sqlite(tmp_path, [make_metadata("1abc", "A", "A", "MK")])
    with pytest.raises(TemplateMetadataVersionError, match=BUILD_SCRIPT) as e:
        _check(path, mode=None, ccd=ccd)
    assert ccd.letter_table_sha1 in str(e.value)
    # An index without a letter hash (built at inference) is not checked
    run_local = metadata_sqlite(
        tmp_path,
        [make_metadata("1abc", "A", "A", "MK")],
        name="run.sqlite",
        letter_table_sha1=None,
    )
    _check(run_local, mode=None, ccd=ccd)


def test_check_arrays_mode_needs_npz(index_with_ccd_letters):
    with pytest.raises(TemplateMetadataVersionError, match="'pkl' files"):
        _check(index_with_ccd_letters, template_file_format="pkl")


def test_check_cif_mode_needs_a_ccd_sqlite(index_with_ccd_letters):
    with pytest.raises(TemplateMetadataVersionError, match="CCD SQLite"):
        _check(index_with_ccd_letters, mode="cif", ccd=BiotiteCCDWrapper())


# ---------------------------------------------------------------------------
# Records from mmCIF files
# ---------------------------------------------------------------------------


def _entry(tmp_path, chains, ccd, *, name="9xyz.cif", **kwargs):
    path = write_synthetic_mmcif(tmp_path / name, chains, **kwargs)
    return build_entry_metadata_from_cif(path, ccd, ccd.letters)


def test_sequence_letters_from_the_ccd(tmp_path, ccd):
    residues = [
        "MET",
        "MSE",
        "SEP",
        "PCA",
        "CRO",
        "DA",
        SyntheticResidue("GLY", atoms="none"),
        "LYS",
    ]
    records, chains = _entry(tmp_path, [SyntheticChain("D", "E", residues)], ccd)
    record = records["D"]
    assert record.pdb_id == "9xyz"
    assert record.label_chain_id == "D"
    assert record.auth_chain_id == "E"
    assert record.sequence == "MMSQXXGK"
    assert record.resolved.tolist() == [True] * 6 + [False, True]
    assert record.has_mmcif and not record.has_array
    assert record.molecule_type == 0
    # sequence[i] is the residue with res_id i + 1
    chain = chains["D"]
    names = dict(zip(chain.res_id.tolist(), chain.res_name.tolist()))
    assert [names[i + 1] for i in range(8)] == [
        "MET",
        "MSE",
        "SEP",
        "PCA",
        "CRO",
        "DA",
        "GLY",
        "LYS",
    ]


def test_resolved_is_decided_after_cleaning(tmp_path, ccd):
    residues = [
        "ALA",
        SyntheticResidue("GLY", atoms="none"),
        SyntheticResidue("GLY", atoms="hydrogens"),
        SyntheticResidue("SER", atoms=[("XX1", "C"), ("XX2", "O")]),
        SyntheticResidue("SER", atoms=[("CA", "C")]),
        "VAL",
    ]
    records, _ = _entry(tmp_path, [SyntheticChain("A", "A", residues)], ccd)
    assert records["A"].resolved.tolist() == [True, False, False, False, True, True]


@pytest.mark.parametrize(
    "names, occupancies, resolved, kept",
    [
        # Higher mean occupancy wins
        (["GLY", "ALA"], [0.4, 0.6], None, "ALA"),
        # A tie goes to the first name in atom order
        (["GLY", "ALA"], [0.5, 0.5], None, "GLY"),
        # A name without coordinates scores lowest
        (["ALA", "GLY"], [0.9, 0.1], [False, True], "GLY"),
    ],
)
def test_single_residue_mask(names, occupancies, resolved, kept):
    """Atoms of one residue ID, three atoms per (name, occupancy)."""
    res_name = np.repeat(np.array(names), 3)
    occupancy = np.repeat(np.array(occupancies, dtype=float), 3)
    coord = np.ones((len(res_name), 3))
    if resolved is not None:
        coord[~np.repeat(np.array(resolved), 3)] = np.nan
    res_id = np.ones(len(res_name), dtype=int)
    mask = tm._single_residue_mask(res_id, res_name, occupancy, coord)
    assert set(res_name[mask]) == {kept}
    assert mask.sum() == 3


def test_release_dates(tmp_path, ccd):
    chain = SyntheticChain("A", "A", ["MET", "LYS"])
    path = write_synthetic_mmcif(
        tmp_path / "1aaa.cif",
        [chain],
        revision_dates=["2005-03-01", "2001-07-09", "2010-01-01"],
    )
    assert release_date_from_cif(CIFFile.read(path)) == date(2001, 7, 9)

    missing = write_synthetic_mmcif(tmp_path / "1aab.cif", [chain], revision_dates=None)
    assert release_date_from_cif(CIFFile.read(missing)) is None
    records, _ = build_entry_metadata_from_cif(missing, ccd, ccd.letters)
    assert records == {}


def test_author_chain_collision_drops_the_entry(tmp_path, ccd):
    # Two protein chains share an author ID
    chains = [
        SyntheticChain("A", "X", ["MET", "LYS"]),
        SyntheticChain("B", "X", ["MET", "LYS"], entity=2),
        SyntheticChain("C", "Y", ["MET", "LYS"], entity=3),
    ]
    records, _ = _entry(tmp_path, chains, ccd)
    assert records == {}


def test_only_protein_chains_are_cleaned(tmp_path, ccd):
    """A non-protein component missing from the CCD does not drop the entry's protein
    chains."""
    chains = [
        SyntheticChain("A", "A", ["MET", "ALA", "LYS"]),
        SyntheticChain(
            "B",
            "B",
            ["DA", "DG", "DC"],
            entity=2,
            polymer_type="polydeoxyribonucleotide",
        ),
        SyntheticChain("C", "C", ["SER", "GLY", "VAL"], entity=3),
    ]
    path = write_synthetic_mmcif(tmp_path / "9dna.cif", chains)
    old_ccd = SQLiteCCD(ccd_sqlite_without(tmp_path / "ccd", ["DG"]))

    records, _ = build_entry_metadata_from_cif(path, old_ccd, ccd.letters)
    assert list(records) == ["A", "C"]
    full_records, _ = build_entry_metadata_from_cif(path, ccd, ccd.letters)
    assert all(_records_equal(records[k], full_records[k]) for k in records)

    # A protein component missing from the CCD still drops the entry
    no_lys = SQLiteCCD(ccd_sqlite_without(tmp_path / "ccd_no_lys", ["LYS"]))
    records, _ = build_entry_metadata_from_cif(path, no_lys, ccd.letters)
    assert records == {}


def test_chain_left_without_atoms_is_an_empty_chain(tmp_path, ccd):
    """A protein chain whose atoms are all removed in cleaning is returned empty and
    gets no record; the other chains of the entry keep their records."""
    non_ccd = SyntheticResidue("ALA", atoms=[("XX1", "C"), ("XX2", "C")])
    chains = [
        SyntheticChain("A", "A", ["MET", "ALA", "LYS"]),
        SyntheticChain("B", "B", [non_ccd, non_ccd], entity=2),
        SyntheticChain("C", "C", ["SER", "GLY", "VAL"], entity=3),
    ]
    path = write_synthetic_mmcif(tmp_path / "9emp.cif", chains)

    cif_file, atom_array = parse_mmcif(path)
    assert np.count_nonzero(atom_array.label_asym_id == "B") > 0
    assert len(clean_template_atom_array(atom_array, cif_file, "B", ccd)) == 0

    records, _ = build_entry_metadata_from_cif(path, ccd, ccd.letters)
    assert list(records) == ["A", "C"]


def test_array_labels(tmp_path):
    def write_array(path, chain_id):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            chain_id=np.array([chain_id] * 3),
            auth_asym_id=np.array(["A"] * 3),
            res_id=np.arange(1, 4),
            res_name=np.array(["MET"] * 3),
            coord=np.zeros((3, 3)),
            occupancy=np.ones(3),
            entity_id=np.ones(3, dtype=int),
            molecule_type_id=np.zeros(3, dtype=int),
        )
        return path

    path = write_array(tmp_path / "1abc" / "1abc_A_B.npz", "A_B")
    record = build_entry_metadata_from_arrays(path, date(2000, 1, 1), STANDARD_LETTERS)
    assert record.label_chain_id == "A_B"
    assert (record.has_array, record.has_mmcif) == (True, False)
    assert record.sequence == "MMM"

    no_prefix = write_array(tmp_path / "1abc" / "A.npz", "A")
    with pytest.raises(ChainRuleError, match="label_mismatch"):
        build_entry_metadata_from_arrays(no_prefix, date(2000, 1, 1), STANDARD_LETTERS)


# ---------------------------------------------------------------------------
# The session fixture index
# ---------------------------------------------------------------------------


def test_array_records_equal_cif_records(template_metadata_fixture, ccd):
    fixture = template_metadata_fixture
    index = SQLiteTemplateMetadataIndex(fixture.metadata_path)
    both_flags = dict(has_array=True, has_mmcif=True)
    n_checked = 0
    for cif_path in sorted(fixture.mmcif_directory.glob("*.cif")):
        pdb_id = cif_path.stem
        cif_records, _ = build_entry_metadata_from_cif(cif_path, ccd, ccd.letters)
        assert cif_records
        for label, cif_record in cif_records.items():
            array_record = build_entry_metadata_from_arrays(
                fixture.structure_array_directory / pdb_id / f"{pdb_id}_{label}.npz",
                cif_record.release_date,
                ccd.letters,
            )
            stored = index.get_by_label_chain(pdb_id, label)
            assert _records_equal(dataclasses.replace(cif_record, **both_flags), stored)
            assert _records_equal(
                dataclasses.replace(array_record, **both_flags), stored
            )
            n_checked += 1
    with sqlite3.connect(fixture.metadata_path) as conn:
        (n_records,) = conn.execute(
            "SELECT COUNT(*) FROM kv WHERE key LIKE 'a/%'"
        ).fetchone()
    assert n_checked == n_records
