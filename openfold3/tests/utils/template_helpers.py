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

"""Shared fixture builders for template tests.

Single source of truth for the on-disk template formats the tests write: template
alignments (``write_sto``, ``write_a3m``), PDB alignment stores
(``write_alignment_store``), template metadata
records and indices (``make_metadata``, ``metadata_sqlite``), synthetic mmCIF files
(``write_synthetic_mmcif``), template candidates (``make_template_candidate``), query
atom arrays (``make_query_atom_array``), template structures with their records and
the alignments of their chains (``write_template_structures``,
``write_template_alignment``) and the in-memory alignments of the hit filter tests
(``InMemoryAlignmentReader``). Kept as plain importable functions (not fixtures)
because callers use them at parametrize/collection time.
"""

import functools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
from biotite.structure import AtomArray
from biotite.structure.io.pdbx import CIFFile

from openfold3.core.data.io.sequence.template_alignment.base import (
    AlignmentSource,
    HitRow,
    QueryRow,
    row_defect,
)
from openfold3.core.data.io.structure.template_metadata import (
    DictTemplateMetadataIndex,
    TemplateChainMetadata,
    TemplateMetadataInfo,
    write_template_metadata_sqlite,
)
from openfold3.core.data.primitives.structure.template import TemplateCandidate
from openfold3.core.data.resources.ccd_one_letter import (
    letter_table_sha1 as compute_letter_table_sha1,
)
from openfold3.core.data.resources.residues import (
    PROTEIN_RESTYPE_1TO3,
    MoleculeType,
)


def make_template_candidate(
    idx_map,
    *,
    pdb_id: str = "1foo",
    label_chain_id: str = "A",
    auth_chain_id: str | None = None,
    row_index: int = 1,
    release_date: date | None = date(2000, 1, 1),
    template_id: str | None = None,
    hit_name: str = "",
    cif_path: Path | None = None,
) -> TemplateCandidate:
    """A TemplateCandidate from a 1-based (query, template) residue map.

    ``template_id`` defaults to ``f"{pdb_id}_{label_chain_id}"`` and
    ``auth_chain_id`` to the label chain ID.
    """
    idx_map = np.ascontiguousarray(idx_map, dtype=np.int64).reshape(-1, 2)
    idx_map.setflags(write=False)
    return TemplateCandidate(
        template_id=template_id or f"{pdb_id}_{label_chain_id}",
        pdb_id=pdb_id,
        auth_chain_id=label_chain_id if auth_chain_id is None else auth_chain_id,
        label_chain_id=label_chain_id,
        row_index=row_index,
        release_date=release_date,
        idx_map=idx_map,
        hit_name=hit_name,
        cif_path=cif_path,
    )


# ---------------------------------------------------------------------------
# Template alignments
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FixtureRow:
    """One alignment row, written in Stockholm column space.

    Attributes:
        name: row name, e.g. ``"1abc_A/5-63"`` or the query name.
        columns: the full column string: uppercase or ``-`` in match columns,
            lowercase or ``.`` in insert columns.
        description: the ``#=GS <name> DE`` text, e.g.
            ``"[subseq from] mol:protein length:65  X"``.
        gs_name: name on the ``#=GS`` line if it differs from ``name`` (the query's
            line carries ``/1-L``).
    """

    name: str
    columns: str
    description: str = ""
    gs_name: str | None = None


def match_mask(query_columns: str) -> str:
    """The RF line of an alignment: ``x`` where the column is a match column."""
    return "".join("x" if c.isupper() or c == "-" else "." for c in query_columns)


def _pp(chunk: str) -> str:
    return "".join("." if c in ".-" else "*" for c in chunk)


def render_sto(
    rows: Sequence[FixtureRow],
    *,
    rf: str | None,
    block_width: int = 200,
    regular: bool = True,
    terminator: bool = True,
    gs_order: Sequence[int] | None = None,
) -> str:
    """The text of an interleaved Stockholm file in the layout hmmalign writes."""
    n_cols = max(len(r.columns) for r in rows)
    longest = max(len(r.name) for r in rows)
    prefixes = [r.name for r in rows]
    prefixes += [f"#=GR {r.name.ljust(longest)} PP" for r in rows]
    prefixes += ["#=GC PP_cons", "#=GC RF"]
    width = max(len(p) for p in prefixes) + 1
    gs_width = max(len(r.gs_name or r.name) for r in rows) + 2

    lines = ["# STOCKHOLM 1.0", ""]
    for i in gs_order if gs_order is not None else range(len(rows)):
        row = rows[i]
        gs = (row.gs_name or row.name).ljust(gs_width)
        lines.append(f"#=GS {gs}DE {row.description}".rstrip())
    n_blocks = max(1, -(-n_cols // block_width))
    for b in range(n_blocks):
        lines.append("")
        start, end = b * block_width, (b + 1) * block_width
        for i, row in enumerate(rows):
            chunk = row.columns[start:end]
            pad = width if regular else width + i % 3
            lines.append(row.name.ljust(pad) + chunk)
            gr = f"#=GR {row.name.ljust(longest)} PP"
            lines.append(gr.ljust(width) + _pp(chunk))
        block_cols = rows[0].columns[start:end]
        lines.append("#=GC PP_cons".ljust(width) + _pp(block_cols))
        if rf is not None:
            lines.append("#=GC RF".ljust(width) + rf[start:end])
    if terminator:
        lines.append("//")
    return "\n".join(lines) + "\n"


def _write(path: Path, data: bytes, zst: bool) -> Path:
    if zst:
        from compression import zstd  # novermin: callers guard on zstd_available()

        data = zstd.compress(data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def write_sto(
    path: Path,
    rows: Sequence[FixtureRow],
    *,
    rf: str | None,
    block_width: int = 200,
    regular: bool = True,
    terminator: bool = True,
    zst: bool = False,
    gs_order: Sequence[int] | None = None,
) -> Path:
    """Writes an interleaved Stockholm file (``render_sto``).

    ``regular=True`` pads every line of a block to one length (the fixed-stride
    layout); ``regular=False`` varies the name padding. ``zst`` compresses the file
    with ``compression.zstd`` (name the path ``*.sto.zst``).
    """
    text = render_sto(
        rows,
        rf=rf,
        block_width=block_width,
        regular=regular,
        terminator=terminator,
        gs_order=gs_order,
    )
    return _write(path, text.encode(), zst)


def write_a3m(
    path: Path,
    rows: Sequence[tuple[str, str, str]],
    *,
    wrap: int | None = None,
    zst: bool = False,
) -> Path:
    """Writes an A3M file from ``(name, description, a3m_row)`` records.

    ``wrap`` splits each sequence over lines of at most that many characters.
    """
    lines = []
    for name, description, sequence in rows:
        lines.append(f">{name} {description}" if description else f">{name}")
        if wrap is None:
            lines.append(sequence)
        else:
            lines.extend(sequence[i : i + wrap] for i in range(0, len(sequence), wrap))
    return _write(path, ("\n".join(lines) + "\n").encode(), zst)


def sto_rows_to_a3m(rows: Sequence[FixtureRow]) -> list[tuple[str, str, str]]:
    """The same rows as A3M records (``.`` removed)."""
    return [(r.name, r.description, r.columns.replace(".", "")) for r in rows]


def write_alignment_store(path: Path, files: Mapping[str, Path]) -> Path:
    """Builds a PDB alignment store from ``{representative: .sto file}``, in-process,
    as ``convert_template_alignments.py`` does."""
    from openfold3.core.data.io.sequence.template_alignment.sqlite_chunks import (
        encode_store_entry,
    )
    from openfold3.core.data.io.sequence.template_alignment.sqlite_chunks import (
        write_alignment_store as write_store,
    )

    entries = (
        encode_store_entry(key, Path(files[key]))
        for key in sorted(files, key=lambda k: k + "|")
    )
    write_store(Path(path), entries, source_root=Path(path).parent)
    return Path(path)


_AMINO = "ACDEFGHIKLMNPQRSTVWY"


def synthetic_alignment(
    n_hits: int,
    *,
    n_match: int = 60,
    query: bool = True,
    query_name: str = "1qry_A",
    insert_residue_in_query: bool = False,
    seed: int = 0,
) -> list[FixtureRow]:
    """Rows of an hmmalign-style alignment: the query (optional) and ``n_hits`` hits.

    Hits cover a random span of match columns, with some deletions and insertions;
    names are ``<pdb>_<chain>/<start>-<end>`` and descriptions carry ``length:N``.
    ``insert_residue_in_query`` puts one query residue in an insert column with a
    compensating deletion, as hmmalign sometimes does.
    """
    rng = np.random.default_rng(seed)
    kinds = []
    for m in range(n_match):
        kinds.append("M")
        # An insert column after every 7th match column
        if (m + 1) % 7 == 0 and m < n_match - 1:
            kinds.append("I")
    if insert_residue_in_query:
        kinds.insert(0, "I")

    query_letters = rng.choice(list(_AMINO), size=n_match)
    query_cols = []
    m = 0
    for kind in kinds:
        if kind == "M":
            query_cols.append(query_letters[m])
            m += 1
        else:
            query_cols.append(".")
    if insert_residue_in_query:
        # 'm' in the leading insert column, '-' in the first match column
        query_cols[0] = query_letters[0].lower()
        query_cols[1] = "-"
    rows = []
    if query:
        rows.append(
            FixtureRow(
                query_name,
                "".join(query_cols),
                f"[subseq from] mol:protein length:{n_match}  QUERY",
                gs_name=f"{query_name}/1-{n_match}",
            )
        )
    for i in range(n_hits):
        a = int(rng.integers(0, n_match - 8))
        b = int(rng.integers(a + 8, n_match + 1))
        cols = []
        m = 0
        for kind in kinds:
            inside = a <= m < b
            if kind == "M":
                if inside and rng.random() > 0.1:
                    cols.append(str(rng.choice(list(_AMINO))))
                else:
                    cols.append("-")
                m += 1
            elif inside and rng.random() < 0.3:
                cols.append(str(rng.choice(list(_AMINO))).lower())
            else:
                cols.append(".")
        n_res = sum(c.isalpha() for c in cols)
        start = int(rng.integers(1, 40))
        end = start + n_res - 1
        pdb = f"{rng.integers(1, 10)}{''.join(rng.choice(list('abcdefghij0123'), 3))}"
        chain = "ABCDEFGH"[i % 8]
        rows.append(
            FixtureRow(
                f"{pdb}_{chain}/{start}-{end}",
                "".join(cols),
                f"[subseq from] mol:protein length:{end + int(rng.integers(0, 30))}"
                f"  PROTEIN {i}",
            )
        )
    return rows


def read_all_rows(reader, n: int = 1000) -> list:
    """Every remaining row of an alignment reader, read ``n`` rows at a time."""
    rows = []
    while batch := reader.read(n):
        rows.extend(batch)
    return rows


# ---------------------------------------------------------------------------
# Template metadata
# ---------------------------------------------------------------------------

#: One-letter table of the 20 standard amino acids (comp_id -> letter)
STANDARD_LETTERS = {
    name: letter for letter, name in PROTEIN_RESTYPE_1TO3.items() if letter != "X"
}


def make_metadata(
    pdb_id: str,
    auth: str,
    label: str,
    sequence: str,
    *,
    resolved=None,
    release_date: date = date(2000, 1, 1),
    has_array: bool = True,
    has_mmcif: bool = True,
    entity_id: int = 1,
    molecule_type: int = int(MoleculeType.PROTEIN),
) -> TemplateChainMetadata:
    """A template chain record; all residues resolved unless ``resolved`` is given."""
    if resolved is None:
        resolved = np.ones(len(sequence), dtype=bool)
    return TemplateChainMetadata(
        pdb_id=pdb_id,
        auth_chain_id=auth,
        label_chain_id=label,
        release_date=release_date,
        sequence_bytes=sequence.encode("ascii"),
        resolved=np.asarray(resolved, dtype=bool),
        has_array=has_array,
        has_mmcif=has_mmcif,
        entity_id=entity_id,
        molecule_type=molecule_type,
    )


def metadata_sqlite(
    tmp_path: Path,
    records: Iterable[TemplateChainMetadata],
    *,
    snapshot_date: date | None = None,
    letter_table_sha1=...,
    letters: Mapping[str, str] | None = None,
    name: str = "template_metadata.sqlite",
    **info_fields,
) -> Path:
    """Writes a template metadata index of ``records`` into ``tmp_path``.

    ``letters`` defaults to ``STANDARD_LETTERS``; ``letter_table_sha1`` defaults to
    the hash of ``letters`` (pass None for an index without one).
    """
    letters = STANDARD_LETTERS if letters is None else letters
    if letter_table_sha1 is ...:
        letter_table_sha1 = compute_letter_table_sha1(letters)
    info = TemplateMetadataInfo(
        snapshot_date=snapshot_date,
        letter_table_sha1=letter_table_sha1,
        **info_fields,
    )
    path = Path(tmp_path) / name
    write_template_metadata_sqlite(list(records), path, info=info, letters=letters)
    return path


# ---------------------------------------------------------------------------
# Synthetic mmCIF files
# ---------------------------------------------------------------------------

TEST_CCD_EXCERPT = (
    Path(__file__).parents[1] / "test_data" / "ccd" / "components.excerpt.cif"
)


@functools.cache
def _ccd_excerpt() -> CIFFile:
    return CIFFile.read(TEST_CCD_EXCERPT)


def ccd_heavy_atoms(comp_id: str) -> list[tuple[str, str]]:
    """``(atom name, element)`` of a component's heavy, non-leaving atoms in the
    test CCD excerpt."""
    atoms = _ccd_excerpt()[comp_id]["chem_comp_atom"]
    names = atoms["atom_id"].as_array(str)
    elements = atoms["type_symbol"].as_array(str)
    leaving = atoms["pdbx_leaving_atom_flag"].as_array(str)
    return [
        (n, e)
        for n, e, l in zip(names, elements, leaving)
        if e not in ("H", "D") and l != "Y"
    ]


def ccd_hydrogens(comp_id: str) -> list[tuple[str, str]]:
    """``(atom name, element)`` of a component's hydrogens in the test CCD excerpt."""
    atoms = _ccd_excerpt()[comp_id]["chem_comp_atom"]
    names = atoms["atom_id"].as_array(str)
    elements = atoms["type_symbol"].as_array(str)
    return [(n, e) for n, e in zip(names, elements) if e in ("H", "D")]


def _ccd_type(comp_id: str) -> str:
    return _ccd_excerpt()[comp_id]["chem_comp"]["type"].as_item()


def ccd_sqlite_without(directory: Path, comp_ids: Iterable[str]) -> Path:
    """A CCD SQLite of the test CCD excerpt without the given components, like a CCD
    older than the entries it is used with."""
    from openfold3.core.data.io.structure.ccd_sqlite import write_ccd_sqlite

    excerpt = CIFFile.read(TEST_CCD_EXCERPT)
    for comp_id in comp_ids:
        del excerpt[comp_id]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    components_cif = directory / "components.cif"
    excerpt.write(components_cif)
    path = directory / "components.sqlite"
    write_ccd_sqlite(components_cif, path, source_date=date(2026, 2, 24))
    return path


@dataclass(frozen=True)
class SyntheticResidue:
    """One residue of a synthetic chain.

    Attributes:
        name: the component ID.
        atoms: "heavy" (the CCD heavy atoms), "none" (unresolved), "hydrogens" (only
            the CCD hydrogens), or an explicit sequence of ``(atom name, element)``.
        occupancy: occupancy of every atom.
        alt_id: alternate location ID of every atom ("." for none).
    """

    name: str
    atoms: str | Sequence[tuple[str, str]] = "heavy"
    occupancy: float = 1.0
    alt_id: str = "."

    def atom_list(self) -> list[tuple[str, str]]:
        if self.atoms == "heavy":
            return ccd_heavy_atoms(self.name)
        if self.atoms == "none":
            return []
        if self.atoms == "hydrogens":
            return ccd_hydrogens(self.name)
        return list(self.atoms)  # type: ignore[arg-type]


@dataclass(frozen=True)
class SyntheticChain:
    """One polymer chain of a synthetic entry.

    ``residues[i]`` is the residue with ``label_seq_id`` i + 1: a ``SyntheticResidue``,
    a residue name (all heavy atoms), or a tuple of residues sharing the position
    (microheterogeneity).
    """

    label: str
    auth: str
    residues: Sequence
    entity: int = 1
    polymer_type: str = "polypeptide(L)"
    residue_ids: Sequence[int] | None = field(default=None)

    def positions(self) -> list[tuple[int, tuple[SyntheticResidue, ...]]]:
        ids = self.residue_ids or range(1, len(self.residues) + 1)
        out = []
        for seq_id, residue in zip(ids, self.residues):
            if isinstance(residue, str):
                residue = SyntheticResidue(residue)
            if isinstance(residue, SyntheticResidue):
                residue = (residue,)
            out.append((seq_id, tuple(residue)))
        return out


def _cif_value(value) -> str:
    text = str(value)
    if text == "" or any(c.isspace() for c in text):
        return f"'{text}'"
    return text


def _loop(name: str, columns: Sequence[str], rows: Iterable[Sequence]) -> list[str]:
    lines = ["loop_"] + [f"_{name}.{column}" for column in columns]
    lines += [" ".join(_cif_value(v) for v in row) for row in rows]
    return lines + ["#"]


def write_synthetic_mmcif(
    path: Path,
    chains: Sequence[SyntheticChain],
    *,
    revision_dates: Sequence[str] | None = ("2000-01-01",),
) -> Path:
    """Writes a minimal mmCIF entry with the given polymer chains.

    The file holds the categories the structure parser and template cleaning read:
    ``entity``, ``entity_poly``, ``entity_poly_seq``, ``struct_asym``,
    ``pdbx_poly_seq_scheme``, ``chem_comp``, ``atom_site`` and, unless
    ``revision_dates`` is None, ``pdbx_audit_revision_history``. The entry ID is the
    file stem. Coordinates are arbitrary but distinct.
    """
    path = Path(path)
    entry_id = path.name.split(".")[0].upper()
    lines = [f"data_{entry_id}", "#", f"_entry.id {entry_id}", "#"]

    if revision_dates is not None:
        lines += _loop(
            "pdbx_audit_revision_history",
            [
                "ordinal",
                "data_content_type",
                "major_revision",
                "minor_revision",
                "revision_date",
            ],
            [(i + 1, "Structure model", 1, i, d) for i, d in enumerate(revision_dates)],
        )

    entities: dict[int, SyntheticChain] = {}
    for chain in chains:
        entities.setdefault(chain.entity, chain)
    lines += _loop("entity", ["id", "type"], [(e, "polymer") for e in sorted(entities)])
    lines += _loop(
        "entity_poly",
        ["entity_id", "type", "pdbx_strand_id"],
        [
            (
                e,
                entities[e].polymer_type,
                ",".join(c.auth for c in chains if c.entity == e),
            )
            for e in sorted(entities)
        ],
    )
    lines += _loop(
        "entity_poly_seq",
        ["entity_id", "num", "mon_id", "hetero"],
        [
            (e, seq_id, residue.name, "y" if len(group) > 1 else "n")
            for e in sorted(entities)
            for seq_id, group in entities[e].positions()
            for residue in group
        ],
    )
    lines += _loop(
        "struct_asym", ["id", "entity_id"], [(c.label, c.entity) for c in chains]
    )

    scheme_rows = []
    atom_rows = []
    atom_index = 0
    for chain in chains:
        for seq_id, group in chain.positions():
            for residue in group:
                atoms = residue.atom_list()
                resolved = bool(atoms)
                scheme_rows.append(
                    (
                        chain.label,
                        chain.entity,
                        seq_id,
                        residue.name,
                        seq_id,
                        seq_id,
                        seq_id if resolved else "?",
                        residue.name if resolved else "?",
                        residue.name if resolved else "?",
                        chain.auth,
                        ".",
                        "y" if len(group) > 1 else "n",
                    )
                )
                for atom_name, element in atoms:
                    atom_index += 1
                    atom_rows.append(
                        (
                            "ATOM",
                            atom_index,
                            element,
                            atom_name,
                            residue.alt_id,
                            residue.name,
                            chain.label,
                            chain.entity,
                            seq_id,
                            "?",
                            f"{1.5 * atom_index:.3f}",
                            f"{0.7 * (atom_index % 11):.3f}",
                            f"{0.3 * (atom_index % 7):.3f}",
                            f"{residue.occupancy:.2f}",
                            "20.00",
                            "?",
                            seq_id,
                            residue.name,
                            chain.auth,
                            atom_name,
                            1,
                        )
                    )
    lines += _loop(
        "pdbx_poly_seq_scheme",
        [
            "asym_id",
            "entity_id",
            "seq_id",
            "mon_id",
            "ndb_seq_num",
            "pdb_seq_num",
            "auth_seq_num",
            "pdb_mon_id",
            "auth_mon_id",
            "pdb_strand_id",
            "pdb_ins_code",
            "hetero",
        ],
        scheme_rows,
    )
    comp_ids = sorted(
        {
            residue.name
            for chain in chains
            for _, group in chain.positions()
            for residue in group
        }
    )
    lines += _loop("chem_comp", ["id", "type"], [(c, _ccd_type(c)) for c in comp_ids])
    lines += _loop(
        "atom_site",
        [
            "group_PDB",
            "id",
            "type_symbol",
            "label_atom_id",
            "label_alt_id",
            "label_comp_id",
            "label_asym_id",
            "label_entity_id",
            "label_seq_id",
            "pdbx_PDB_ins_code",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
            "occupancy",
            "B_iso_or_equiv",
            "pdbx_formal_charge",
            "auth_seq_id",
            "auth_comp_id",
            "auth_asym_id",
            "auth_atom_id",
            "pdbx_PDB_model_num",
        ],
        atom_rows,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------------------
# Template hit filter: in-memory alignments
# ---------------------------------------------------------------------------


def make_hit_row(
    row_index: int,
    name: str,
    aligned: str | bytes,
    description: str | None = None,
    *,
    n_match_columns: int | None = None,
    defect=None,
) -> HitRow:
    """A hit row in A3M form.

    ``description`` defaults to ``"mol:protein length:<end>"`` (from the name's span,
    or the residue count). With ``n_match_columns`` the defect is computed as a
    reader would.
    """
    aligned = aligned.encode("ascii") if isinstance(aligned, str) else aligned
    if description is None:
        tail = name.rsplit("-", 1)[-1]
        length = int(tail) if tail.isdigit() else len(aligned.replace(b"-", b""))
        description = f"mol:protein length:{length}"
    if defect is None and n_match_columns is not None:
        defect = row_defect(aligned, n_match_columns)
    return HitRow(
        row_index=row_index,
        name=name,
        description=description,
        aligned=aligned,
        defect=defect,
    )


class InMemoryAlignmentReader:
    """An alignment reader over a list of hit rows (the ``AlignmentReader`` protocol).

    Records the size of every ``read`` call in ``read_calls``. The match column count
    is the query's, or ``n_match_columns`` once a row has been read when there is no
    query.
    """

    def __init__(
        self,
        rows: Sequence[HitRow],
        *,
        query: QueryRow | None = None,
        n_match_columns: int | None = None,
        path: Path = Path("in_memory.a3m"),
    ) -> None:
        self.rows = list(rows)
        self._query = query
        self._n_match_columns = (
            query.n_match_columns if query is not None else n_match_columns
        )
        self.source = AlignmentSource("file", Path(path), None, len(self.rows))
        self.read_calls: list[int] = []
        self.rows_consumed = 0
        self.exhausted = False
        self.truncated_at: int | None = None

    @property
    def query(self) -> QueryRow | None:
        return self._query

    @property
    def n_match_columns(self) -> int | None:
        if self._query is None and self.rows_consumed == 0:
            return None
        return self._n_match_columns

    def read(self, n: int) -> list[HitRow]:
        self.read_calls.append(n)
        batch = self.rows[self.rows_consumed : self.rows_consumed + n]
        self.rows_consumed += len(batch)
        if len(batch) < n:
            self.exhausted = True
        return batch


def in_memory_reader(
    rows: Sequence[HitRow], query: str | None, **kwargs
) -> InMemoryAlignmentReader:
    """An in-memory reader with a query row of sequence ``query`` (None: no query
    row)."""
    query_row = None if query is None else QueryRow("query", query.upper(), len(query))
    return InMemoryAlignmentReader(rows, query=query_row, **kwargs)


def metadata_index(
    records: Iterable[TemplateChainMetadata],
) -> DictTemplateMetadataIndex:
    """An in-memory template metadata index of ``records``."""
    return DictTemplateMetadataIndex(
        records,
        info=TemplateMetadataInfo(letter_table_sha1=None),
        letters=STANDARD_LETTERS,
    )


# ---------------------------------------------------------------------------
# Query atom arrays, template structures and their alignments
# ---------------------------------------------------------------------------

_QUERY_ATOMS = ("N", "CA", "C", "CB")


def make_query_atom_array(
    chains: Mapping[str, str],
    *,
    res_ids: Mapping[str, Sequence[int]] | None = None,
    atomized: Iterable[tuple[str, int]] = (),
    molecule_types: Mapping[str, MoleculeType] | None = None,
) -> AtomArray:
    """A tokenized query atom array of protein chains (N, CA, C, CB per residue).

    Args:
        chains: chain ID -> one-letter sequence (in token order).
        res_ids: chain ID -> residue IDs (default 1..N).
        atomized: ``(chain ID, residue ID)`` of residues tokenized per atom.
        molecule_types: chain ID -> molecule type (default protein).
    """
    rows = []
    token = 0
    for chain_id, sequence in chains.items():
        ids = (res_ids or {}).get(chain_id) or range(1, len(sequence) + 1)
        moltype = (molecule_types or {}).get(chain_id, MoleculeType.PROTEIN)
        for res_id, letter in zip(ids, sequence, strict=True):
            per_atom = (chain_id, res_id) in set(atomized)
            for i, atom_name in enumerate(_QUERY_ATOMS):
                if per_atom and i > 0:
                    token += 1
                rows.append(
                    (
                        chain_id,
                        res_id,
                        PROTEIN_RESTYPE_1TO3[letter],
                        atom_name,
                        token,
                        moltype,
                    )
                )
            token += 1
    atom_array: AtomArray = AtomArray(len(rows))
    atom_array.chain_id[:] = [r[0] for r in rows]
    atom_array.res_id[:] = [r[1] for r in rows]
    atom_array.res_name[:] = [r[2] for r in rows]
    atom_array.atom_name[:] = [r[3] for r in rows]
    atom_array.element[:] = [r[3][0] for r in rows]
    atom_array.coord = np.arange(len(rows) * 3, dtype=float).reshape(-1, 3)
    token_ids = np.array([r[4] for r in rows])
    atom_array.set_annotation("token_id", token_ids)
    _, positions = np.unique(token_ids, return_inverse=True)
    atom_array.set_annotation("token_position", positions)
    atom_array.set_annotation("molecule_type_id", np.array([int(r[5]) for r in rows]))
    return atom_array


def write_template_structures(
    root: Path,
    ccd,
    entries: Mapping[str, Sequence["SyntheticChain"]],
    *,
    release_dates: Mapping[str, str] | None = None,
    arrays: bool = True,
) -> tuple[dict[tuple[str, str], TemplateChainMetadata], Path, Path]:
    """Writes synthetic template entries as mmCIF files (and structure arrays).

    Returns:
        The records by ``(pdb_id, label chain)`` (``has_array`` iff arrays are
        written), the mmCIF directory and the structure array directory.
    """
    import dataclasses as _dataclasses

    from openfold3.core.data.io.structure.atom_array import write_atomarray_to_npz
    from openfold3.core.data.io.structure.template_metadata import (
        build_entry_metadata_from_cif,
    )

    cif_dir = Path(root) / "mmcifs"
    array_dir = Path(root) / "arrays"
    cif_dir.mkdir(parents=True, exist_ok=True)
    array_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for pdb_id, chains in entries.items():
        date_str = (release_dates or {}).get(pdb_id, "2000-01-01")
        cif_path = write_synthetic_mmcif(
            cif_dir / f"{pdb_id}.cif", chains, revision_dates=(date_str,)
        )
        built, cleaned = build_entry_metadata_from_cif(cif_path, ccd, ccd.letters)
        for label, record in built.items():
            if arrays:
                path = array_dir / pdb_id / f"{pdb_id}_{label}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                write_atomarray_to_npz(cleaned[label], path)
            records[(pdb_id, label)] = _dataclasses.replace(record, has_array=arrays)
    return records, cif_dir, array_dir


def write_template_alignment(
    path: Path, query: str, records: Iterable[TemplateChainMetadata]
) -> Path:
    """Writes an A3M alignment of the query with one hit row per record (aligned with
    Kalign, in hmmsearch form)."""
    from openfold3.core.data.pipelines.preprocessing.template_inference import (
        kalign_hit_row,
        write_alignment_a3m,
    )

    rows = []
    for record in records:
        row = kalign_hit_row(query, record)
        assert row is not None, record
        rows.append(row)
    write_alignment_a3m(Path(path), query, rows)
    return Path(path)


def template_metadata_for(
    tmp_path: Path, records: Iterable[TemplateChainMetadata], ccd, **kwargs
) -> Path:
    """A template metadata index of records built with the CCD SQLite's letters."""
    return metadata_sqlite(
        tmp_path,
        records,
        letters=ccd.letters,
        letter_table_sha1=ccd.letter_table_sha1,
        **kwargs,
    )


#: Query of the training template fixture and its templates: each template is the
#: query with a few substitutions, so none is a subsequence of the query
TRAINING_QUERY = "MKTAYIAKQRGSLEVFHNWPDCAKTIRGLV"
_TRAINING_TEMPLATES = {
    # pdb_id: (substituted positions, release date, structure array written)
    "1abc": ((3, 10, 20), "2000-01-01", True),
    "2def": ((5, 15, 25), "2001-01-01", True),
    "3ghi": ((7, 17, 27), "2025-01-01", True),
    "4jkl": ((2, 12, 22), "2002-01-01", False),
    "5mno": ((1, 11, 29), "2003-01-01", True),
}


def _substituted(sequence: str, positions: Sequence[int]) -> str:
    letters = list(sequence)
    for i in positions:
        letters[i] = "W" if letters[i] != "W" else "Y"
    return "".join(letters)


@dataclass
class TrainingTemplateFixture:
    """Template inputs of one training entry (``1qry``, a homodimer of
    ``TRAINING_QUERY``) and the paths of a dataset config using them."""

    root: Path
    records: dict
    alignment_directory: Path
    metadata_path: Path
    structure_array_directory: Path
    mmcif_directory: Path
    ccd_path: Path
    dataset_cache_file: Path

    def dataset_paths(self, mode: str = "arrays", **overrides) -> dict:
        paths = {
            "alignments_directory": None,
            "alignment_array_directory": self.root,
            "dataset_cache_file": self.dataset_cache_file,
            "target_structures_directory": self.root,
            "target_structure_file_format": "npz",
            "reference_molecule_directory": self.root,
            "template_alignment_directory": self.alignment_directory,
            "template_metadata_path": self.metadata_path,
        }
        if mode == "arrays":
            paths["template_structure_array_directory"] = self.structure_array_directory
            paths["template_file_format"] = "npz"
        else:
            paths["template_structures_directory"] = self.mmcif_directory
            paths["template_file_format"] = "cif"
            paths["ccd_file"] = self.ccd_path
        paths.update(overrides)
        return paths


def write_training_template_fixture(
    root: Path, ccd_path: Path, *, release_date: date | None = date(2020, 6, 1)
) -> TrainingTemplateFixture:
    """Writes the template inputs and a JSON dataset cache of entry ``1qry``.

    Chains A and B of 1qry are copies of one entity with alignment representative
    ``1qry_A``; its alignment lists ``1abc``, ``2def``, ``3ghi`` (released 2025),
    ``4jkl`` (no structure array) and ``5mno``, in that order.
    """
    from openfold3.core.data.io.dataset_cache import write_datacache_to_json
    from openfold3.core.data.io.structure.ccd_sqlite import SQLiteCCD
    from openfold3.core.data.primitives.caches.format import (
        ClusteredDatasetCache,
        ClusteredDatasetChainData,
        ClusteredDatasetStructureData,
    )

    root = Path(root)
    ccd = SQLiteCCD(ccd_path)
    try:
        entries = {
            pdb_id: [
                SyntheticChain(
                    "A",
                    "A",
                    [
                        PROTEIN_RESTYPE_1TO3[c]
                        for c in _substituted(TRAINING_QUERY, pos)
                    ],
                )
            ]
            for pdb_id, (pos, _, _) in _TRAINING_TEMPLATES.items()
        }
        dates = {pdb_id: d for pdb_id, (_, d, _) in _TRAINING_TEMPLATES.items()}
        records, cif_dir, array_dir = write_template_structures(
            root / "templates", ccd, entries, release_dates=dates
        )
        import dataclasses as _dataclasses

        for pdb_id, (_, _, has_array) in _TRAINING_TEMPLATES.items():
            if not has_array:
                (array_dir / pdb_id / f"{pdb_id}_A.npz").unlink()
                records[(pdb_id, "A")] = _dataclasses.replace(
                    records[(pdb_id, "A")], has_array=False
                )
        ordered = [records[(pdb_id, "A")] for pdb_id in _TRAINING_TEMPLATES]
        alignment_directory = root / "alignments"
        write_template_alignment(
            alignment_directory / "1qry_A" / "hmm_output.a3m", TRAINING_QUERY, ordered
        )
        metadata_path = template_metadata_for(root, ordered, ccd)
    finally:
        ccd.close()

    chains = {
        chain_id: ClusteredDatasetChainData(
            label_asym_id=chain_id,
            auth_asym_id=chain_id,
            entity_id=1,
            molecule_type="PROTEIN",
            reference_mol_id=None,
            alignment_representative_id="1qry_A",
            cluster_id="prot-0",
            cluster_size=1,
        )
        for chain_id in ("A", "B")
    }
    cache = ClusteredDatasetCache(
        name="templates",
        structure_data={
            "1qry": ClusteredDatasetStructureData(
                release_date=release_date, resolution=2.0, chains=chains, interfaces={}
            )
        },
        reference_molecule_data={},
    )
    dataset_cache_file = root / "dataset_cache.json"
    write_datacache_to_json(cache, dataset_cache_file)
    return TrainingTemplateFixture(
        root=root,
        records=records,
        alignment_directory=alignment_directory,
        metadata_path=metadata_path,
        structure_array_directory=array_dir,
        mmcif_directory=cif_dir,
        ccd_path=ccd_path,
        dataset_cache_file=dataset_cache_file,
    )


def make_training_dataset(
    fixture: TrainingTemplateFixture,
    dataset_class: str = "WeightedPDBDataset",
    *,
    mode: str = "arrays",
    template: Mapping | None = None,
    **path_overrides,
):
    """A training dataset of the fixture entry, built from a validated config."""
    from openfold3.core.data.framework.single_datasets.abstract_single import (
        DATASET_REGISTRY,
    )
    from openfold3.projects.of3_all_atom.config.dataset_configs import (
        DATASET_CONFIG_REGISTRY,
    )

    config = DATASET_CONFIG_REGISTRY.get(dataset_class).model_validate(
        {
            "name": "templates",
            "dataset_paths": fixture.dataset_paths(mode, **path_overrides),
            **({"template": dict(template)} if template is not None else {}),
        }
    )
    return DATASET_REGISTRY[dataset_class](config)
