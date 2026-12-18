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

"""Per-chain metadata of template structures, and its SQLite index.

Template hits are filtered on four quantities of the hit's structure chain: its
release date, its author -> label chain ID mapping, its full sequence and the residues
it resolves. They are computed once per protein chain of an mmCIF mirror by
``scripts/data_preprocessing/build_template_metadata.py`` and stored in one SQLite
file, read lazily and read-only by every worker.

Index layout (a single ``kv`` table, see ``primitives/caches/sqlite_kv.py``, 4 KiB
pages):
- ``meta``: UTF-8 JSON of ``TemplateMetadataInfo``;
- ``letters``: UTF-8 JSON of the one-letter table the sequences were built with
  (``resources/ccd_one_letter.py``), entries that are not "X" only;
- ``a/{pdb}/{auth}``: the record of an author chain (``encode_record``), the primary
  key. The PDB ID is lowercase; chain IDs are kept exactly;
- ``l/{pdb}/{label}``: the author chain ID of a label chain, as ASCII.

Record rules, applied to the parsed and cleaned structure (as used for template
featurization):
- R1: one label chain per record; for an array, the label is the file stem without
  the ``{pdb}_`` prefix;
- R2: exactly one non-empty author chain ID, one entity and one molecule type;
- R3: residue IDs are contiguous, 1..N;
- R4: one residue per residue ID (microheterogeneity), as chosen by the parser's
  altloc selection (``parse_mmcif``); a residue ID that still has several names
  keeps the one of ``select_single_residue_per_res_id``;
- R5: the sequence uses the CCD one-letter code ("X" by default); a residue is
  resolved if any of its kept atoms has coordinates;
- R6: author -> label is a bijection over all polymer chains of the entry, otherwise
  the entry gets no records.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import os
import sqlite3
import struct
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from datetime import date
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol

import numpy as np
from biotite.structure import AtomArray
from biotite.structure.io.pdbx import CIFFile

from openfold3.core.data.io.structure.atom_array import write_atomarray_to_npz
from openfold3.core.data.io.structure.cif import SkippedStructure, parse_mmcif
from openfold3.core.data.primitives.caches.sqlite_kv import (
    ReadOnlySQLite,
    write_sqlite_kv,
)
from openfold3.core.data.primitives.structure.metadata import (
    get_cif_block,
    get_release_date,
)
from openfold3.core.data.resources.ccd_one_letter import (
    UNKNOWN_LETTER,
    OneLetterTable,
)
from openfold3.core.data.resources.residues import MoleculeType

if TYPE_CHECKING:
    from openfold3.core.data.io.structure.ccd_sqlite import CCDLike

logger = logging.getLogger(__name__)

TEMPLATE_METADATA_FORMAT = "of3-template-metadata"
TEMPLATE_METADATA_SCHEMA_VERSION = 1

BUILD_HINT = (
    "Build a template metadata index with "
    "scripts/data_preprocessing/build_template_metadata.py."
)

META_KEY = "meta"
LETTERS_KEY = "letters"
AUTHOR_KEY_PREFIX = "a/"
LABEL_KEY_PREFIX = "l/"

RECORD_VERSION = 1
_FLAG_HAS_ARRAY = 1
_FLAG_HAS_MMCIF = 2
_RECORD_HEADER = struct.Struct("<BBIIIBBB")
_PAGE_SIZE = 4096

#: The annotations of a chain array that a record is built from
_ARRAY_FIELDS = (
    "chain_id",
    "auth_asym_id",
    "res_id",
    "res_name",
    "coord",
    "occupancy",
    "entity_id",
    "molecule_type_id",
)

StructureMode = Literal["arrays", "cif"]


class TemplateMetadataVersionError(ValueError):
    """A template metadata index that cannot be used with the configuration."""


class ChainRuleError(ValueError):
    """A chain that breaks a record rule (R1-R3), e.g. ``"multi_auth"``."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class TemplateChainMetadata:
    """Metadata of one protein chain of a template structure.

    ``sequence[i]`` is the residue with ``res_id`` (``label_seq_id``) ``i + 1``,
    resolved or not. No generated ``__eq__``: the mask is an array.

    Attributes:
        pdb_id (str):
            PDB ID, lowercase.
        auth_chain_id (str):
            Author chain ID (case-sensitive).
        label_chain_id (str):
            Label chain ID (case-sensitive); the key of the chain's array file.
        release_date (date):
            The entry's earliest revision date.
        sequence_bytes (bytes):
            One-letter sequence of the full chain, as ASCII.
        resolved (np.ndarray):
            Read-only bool array, True for residues with coordinates.
        has_array (bool):
            Whether a structure array was written for the chain.
        has_mmcif (bool):
            Whether the chain's mmCIF file is available.
        entity_id (int):
            Entity ID of the chain.
        molecule_type (int):
            ``MoleculeType`` value of the chain.
    """

    pdb_id: str
    auth_chain_id: str
    label_chain_id: str
    release_date: date
    sequence_bytes: bytes
    resolved: np.ndarray
    has_array: bool
    has_mmcif: bool
    entity_id: int
    molecule_type: int

    @property
    def sequence(self) -> str:
        """One-letter sequence of the full chain."""
        return self.sequence_bytes.decode("ascii")

    @property
    def n_res(self) -> int:
        return len(self.sequence_bytes)


def structure_available(md: TemplateChainMetadata, mode: StructureMode | None) -> bool:
    """Whether a record's structure can be loaded in a structure mode (training: one
    mode per run; inference: None, either source)."""
    if mode == "arrays":
        return md.has_array
    if mode == "cif":
        return md.has_mmcif
    return md.has_array or md.has_mmcif


@dataclasses.dataclass(frozen=True)
class TemplateMetadataInfo:
    """The ``meta`` row of a template metadata index.

    Attributes:
        format (str):
            Always ``"of3-template-metadata"``.
        schema_version (int):
            Version of the record and key layout.
        snapshot_date (date | None):
            Copy date of the mmCIF mirror the index was built from; None for an index
            built at inference from local or downloaded files.
        letter_table_sha1 (str | None):
            Hash of the one-letter table (``letters`` row), or None if it was derived
            on the fly.
    """

    format: str = TEMPLATE_METADATA_FORMAT
    schema_version: int = TEMPLATE_METADATA_SCHEMA_VERSION
    snapshot_date: date | None = None
    letter_table_sha1: str | None = None

    def to_json(self) -> bytes:
        out = dataclasses.asdict(self)
        out["snapshot_date"] = (
            None if self.snapshot_date is None else self.snapshot_date.isoformat()
        )
        return json.dumps(out, sort_keys=True).encode()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TemplateMetadataInfo:
        """Builds the info from a decoded meta row; unknown keys are ignored."""
        names = {field.name for field in dataclasses.fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in names}
        if kwargs.get("snapshot_date") is not None:
            kwargs["snapshot_date"] = date.fromisoformat(kwargs["snapshot_date"])
        return cls(**kwargs)


def _info_from_meta_row(path: Path | str, data: bytes | None) -> TemplateMetadataInfo:
    """Decodes and checks a meta row.

    Raises:
        TemplateMetadataVersionError:
            If the row is missing or not of a supported format and schema version.
    """
    if data is None:
        raise TemplateMetadataVersionError(
            f"{path} is not a template metadata index: it has no meta row. {BUILD_HINT}"
        )
    meta = json.loads(data)
    if meta.get("format") != TEMPLATE_METADATA_FORMAT:
        raise TemplateMetadataVersionError(
            f"{path} is not a template metadata index (format "
            f"{meta.get('format')!r}, expected {TEMPLATE_METADATA_FORMAT!r}). "
            f"{BUILD_HINT}"
        )
    if meta.get("schema_version") != TEMPLATE_METADATA_SCHEMA_VERSION:
        raise TemplateMetadataVersionError(
            f"{path} has schema version {meta.get('schema_version')!r}; this code "
            f"reads version {TEMPLATE_METADATA_SCHEMA_VERSION}. {BUILD_HINT}"
        )
    return TemplateMetadataInfo.from_dict(meta)


# ---------------------------------------------------------------------------
# Record encoding
# ---------------------------------------------------------------------------


def author_key(pdb_id: str, auth_chain_id: str) -> str:
    """Index key of an author chain's record."""
    return f"{AUTHOR_KEY_PREFIX}{pdb_id.lower()}/{auth_chain_id}"


def label_key(pdb_id: str, label_chain_id: str) -> str:
    """Index key of a label chain's pointer to its author chain."""
    return f"{LABEL_KEY_PREFIX}{pdb_id.lower()}/{label_chain_id}"


def encode_record(md: TemplateChainMetadata) -> bytes:
    """Encodes a record in the version 1 layout.

    Layout (little-endian): version (u8), flags (u8; bit 0 has_array, bit 1
    has_mmcif), release date ordinal (u32), n_res (u32), entity ID (u32), molecule
    type (u8), label and author chain ID lengths (u8 each), the label and author
    chain IDs, the sequence (n_res bytes) and the packed resolved mask.
    """
    label = md.label_chain_id.encode("ascii")
    auth = md.auth_chain_id.encode("ascii")
    if len(label) > 255 or len(auth) > 255:
        raise ValueError(
            f"Chain ID too long: {md.label_chain_id!r}/{md.auth_chain_id!r}"
        )
    flags = (_FLAG_HAS_ARRAY if md.has_array else 0) | (
        _FLAG_HAS_MMCIF if md.has_mmcif else 0
    )
    header = _RECORD_HEADER.pack(
        RECORD_VERSION,
        flags,
        md.release_date.toordinal(),
        md.n_res,
        int(md.entity_id),
        int(md.molecule_type),
        len(label),
        len(auth),
    )
    return b"".join(
        (header, label, auth, md.sequence_bytes, np.packbits(md.resolved).tobytes())
    )


def decode_record(pdb_id: str, key_auth: str, buf: bytes) -> TemplateChainMetadata:
    """Decodes a record stored under ``a/{pdb_id}/{key_auth}``.

    Args:
        pdb_id (str):
            The entry's PDB ID, lowercase.
        key_auth (str):
            The author chain ID of the key.
        buf (bytes):
            The stored record.

    Raises:
        ValueError:
            If the record version is unknown.
    """
    (version, flags, ordinal, n_res, entity_id, molecule_type, n_label, n_auth) = (
        _RECORD_HEADER.unpack_from(buf)
    )
    if version != RECORD_VERSION:
        raise ValueError(
            f"Bad template metadata record {pdb_id}/{key_auth}: record version "
            f"{version}, expected {RECORD_VERSION}"
        )

    offset = _RECORD_HEADER.size
    label = buf[offset : offset + n_label].decode("ascii")
    offset += n_label
    auth = buf[offset : offset + n_auth].decode("ascii")
    offset += n_auth
    sequence_bytes = bytes(buf[offset : offset + n_res])
    offset += n_res
    resolved = np.unpackbits(
        np.frombuffer(buf, dtype=np.uint8, count=(n_res + 7) // 8, offset=offset),
        count=n_res,
    ).astype(bool)
    resolved.setflags(write=False)

    return TemplateChainMetadata(
        pdb_id=pdb_id,
        auth_chain_id=auth,
        label_chain_id=label,
        release_date=date.fromordinal(ordinal),
        sequence_bytes=sequence_bytes,
        resolved=resolved,
        has_array=bool(flags & _FLAG_HAS_ARRAY),
        has_mmcif=bool(flags & _FLAG_HAS_MMCIF),
        entity_id=entity_id,
        molecule_type=molecule_type,
    )


# ---------------------------------------------------------------------------
# Index readers
# ---------------------------------------------------------------------------


class TemplateMetadataIndex(Protocol):
    """Lookup of template chain records by author or label chain ID."""

    def get_by_author_chain(
        self, pdb_id: str, auth_chain_id: str
    ) -> TemplateChainMetadata | None: ...

    def get_by_label_chain(
        self, pdb_id: str, label_chain_id: str
    ) -> TemplateChainMetadata | None: ...

    @property
    def info(self) -> TemplateMetadataInfo: ...

    @property
    def letters(self) -> OneLetterTable: ...

    def close(self) -> None: ...


class SQLiteTemplateMetadataIndex:
    """Template metadata index read from an SQLite file.

    The connection opens lazily on the first lookup in each process and is shared
    with every reader of the same file in that process (``ReadOnlySQLite``). A file
    that cannot be opened raises ``FileNotFoundError``, not a version error: it may
    be transient.

    Args:
        path (Path):
            Path to the index file.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(os.path.realpath(path))
        self._db = ReadOnlySQLite(self._path)
        self._info: TemplateMetadataInfo | None = None
        self._letters: dict[str, str] | None = None

    @property
    def info(self) -> TemplateMetadataInfo:
        """The index's meta row (read once).

        Raises:
            TemplateMetadataVersionError:
                If the file is not a supported template metadata index.
        """
        if self._info is None:
            try:
                data = self._db.get(META_KEY)
            except sqlite3.DatabaseError as e:
                raise TemplateMetadataVersionError(
                    f"{self._path} is not a template metadata index ({e}). {BUILD_HINT}"
                ) from e
            self._info = _info_from_meta_row(self._path, data)
        return self._info

    @property
    def letters(self) -> OneLetterTable:
        """The one-letter table the records were built with (read once)."""
        if self._letters is None:
            data = self._db.get(LETTERS_KEY)
            if data is None:
                raise TemplateMetadataVersionError(
                    f"{self._path} has no one-letter table row. {BUILD_HINT}"
                )
            self._letters = json.loads(data)
        return self._letters

    def get_by_author_chain(
        self, pdb_id: str, auth_chain_id: str
    ) -> TemplateChainMetadata | None:
        """The record of an author chain, or None if the index has none."""
        pdb_id = pdb_id.lower()
        buf = self._db.get(author_key(pdb_id, auth_chain_id))
        return None if buf is None else decode_record(pdb_id, auth_chain_id, buf)

    def get_by_label_chain(
        self, pdb_id: str, label_chain_id: str
    ) -> TemplateChainMetadata | None:
        """The record of a label chain, or None if the index has none."""
        pdb_id = pdb_id.lower()
        pointer = self._db.get(label_key(pdb_id, label_chain_id))
        if pointer is None:
            return None
        return self.get_by_author_chain(pdb_id, pointer.decode("ascii"))

    def close(self) -> None:
        """Closes this process's connection.

        The meta row and the one-letter table are read again too, so a replaced file
        is seen whole. The next lookup reopens the connection.
        """
        self._db.close()
        self._info = None
        self._letters = None

    def __getstate__(self) -> dict[str, Any]:
        return {"path": str(self._path)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        SQLiteTemplateMetadataIndex.__init__(self, Path(state["path"]))


class DictTemplateMetadataIndex:
    """In-memory template metadata index.

    Collects the records built at inference before they are written, and serves as
    a small index in tests.

    Args:
        records (Iterable[TemplateChainMetadata]):
            Initial records.
        info (TemplateMetadataInfo):
            The index's meta information.
        letters (OneLetterTable):
            The one-letter table the records were built with.
    """

    def __init__(
        self,
        records: Iterable[TemplateChainMetadata] = (),
        *,
        info: TemplateMetadataInfo,
        letters: OneLetterTable,
    ) -> None:
        self._info = info
        self._letters = letters
        self._by_author: dict[tuple[str, str], TemplateChainMetadata] = {}
        self._label_to_author: dict[tuple[str, str], str] = {}
        for record in records:
            self.add(record)

    @property
    def info(self) -> TemplateMetadataInfo:
        return self._info

    @property
    def letters(self) -> OneLetterTable:
        return self._letters

    def add(self, record: TemplateChainMetadata) -> None:
        """Adds a record (callers add a chain only if neither of its keys is taken)."""
        pdb_id = record.pdb_id.lower()
        self._by_author[(pdb_id, record.auth_chain_id)] = record
        self._label_to_author[(pdb_id, record.label_chain_id)] = record.auth_chain_id

    def records(self) -> Iterator[TemplateChainMetadata]:
        """The records, in insertion order."""
        return iter(list(self._by_author.values()))

    def __len__(self) -> int:
        return len(self._by_author)

    def get_by_author_chain(
        self, pdb_id: str, auth_chain_id: str
    ) -> TemplateChainMetadata | None:
        return self._by_author.get((pdb_id.lower(), auth_chain_id))

    def get_by_label_chain(
        self, pdb_id: str, label_chain_id: str
    ) -> TemplateChainMetadata | None:
        pdb_id = pdb_id.lower()
        auth = self._label_to_author.get((pdb_id, label_chain_id))
        return None if auth is None else self._by_author[(pdb_id, auth)]

    def close(self) -> None:
        pass


class OverlayTemplateMetadataIndex:
    """Several template metadata indices looked up in order.

    A lookup returns the first record for which ``prefer`` holds, otherwise the
    first record found. Records are never merged. A decode error in any index
    propagates.

    Args:
        *indices (TemplateMetadataIndex):
            The indices, in lookup order.
        prefer (Callable[[TemplateChainMetadata], bool] | None):
            Which records to prefer; None returns the first record found.
    """

    def __init__(
        self,
        *indices: TemplateMetadataIndex,
        prefer: Callable[[TemplateChainMetadata], bool] | None = None,
    ) -> None:
        self._indices = indices
        self._prefer = prefer

    @property
    def info(self) -> TemplateMetadataInfo:
        return self._indices[0].info

    @property
    def letters(self) -> OneLetterTable:
        return self._indices[0].letters

    def _first(
        self, get: Callable[[TemplateMetadataIndex], TemplateChainMetadata | None]
    ) -> TemplateChainMetadata | None:
        found = None
        for index in self._indices:
            record = get(index)
            if record is None:
                continue
            if self._prefer is None or self._prefer(record):
                return record
            if found is None:
                found = record
        return found

    def get_by_author_chain(
        self, pdb_id: str, auth_chain_id: str
    ) -> TemplateChainMetadata | None:
        return self._first(
            lambda index: index.get_by_author_chain(pdb_id, auth_chain_id)
        )

    def get_by_label_chain(
        self, pdb_id: str, label_chain_id: str
    ) -> TemplateChainMetadata | None:
        return self._first(
            lambda index: index.get_by_label_chain(pdb_id, label_chain_id)
        )

    def close(self) -> None:
        for index in self._indices:
            index.close()


# ---------------------------------------------------------------------------
# Compatibility check
# ---------------------------------------------------------------------------


def check_template_metadata_index(
    path: Path | str,
    *,
    mode: StructureMode | None,
    template_file_format: str | None,
    ccd: CCDLike | None,
) -> TemplateMetadataInfo:
    """Checks that an index can be used with a run's configuration.

    Run once in the main process (dataset construction, inference data preparation).
    The connection is closed again, so workers open their own connections.

    Args:
        path (Path | str):
            Path to the index.
        mode (StructureMode | None):
            The training run's structure mode, or None at inference.
        template_file_format (str | None):
            The configured template structure file format (checked in arrays mode).
        ccd (CCDLike | None):
            The configured CCD.

    Returns:
        TemplateMetadataInfo:
            The index's meta row.

    Raises:
        TemplateMetadataVersionError:
            If the index is missing, of another format or schema version, built with
            another one-letter table than the configured CCD SQLite, structure arrays
            are configured in another format than the index's npz arrays, or raw
            mmCIF structures are used without a CCD SQLite.
    """
    from openfold3.core.data.io.structure.ccd_sqlite import SQLiteCCD

    path = Path(path)
    if not path.is_file():
        raise TemplateMetadataVersionError(
            f"Template metadata index not found: {path}. {BUILD_HINT}"
        )

    index = SQLiteTemplateMetadataIndex(path)
    try:
        info = index.info
    finally:
        index.close()

    def error(detail: str) -> TemplateMetadataVersionError:
        return TemplateMetadataVersionError(f"{path}: {detail} {BUILD_HINT}")

    if (
        isinstance(ccd, SQLiteCCD)
        and info.letter_table_sha1 is not None
        and ccd.letter_table_sha1 != info.letter_table_sha1
    ):
        raise error(
            f"the index was built with one-letter table {info.letter_table_sha1}, "
            f"the CCD {ccd.path} has {ccd.letter_table_sha1}. Rebuild the index with "
            "this CCD, or configure the CCD it was built with."
        )

    # The index builder writes its structure arrays as npz files
    if mode == "arrays" and template_file_format != "npz":
        raise error(
            f"the arrays are configured as {template_file_format!r} files, the "
            "index was built with 'npz' arrays."
        )
    if mode == "cif" and not isinstance(ccd, SQLiteCCD):
        raise error(
            "raw mmCIF template structures are cleaned with a CCD SQLite; set "
            "the CCD file to one (scripts/data_preprocessing/build_ccd_sqlite.py)."
        )
    return info


# ---------------------------------------------------------------------------
# Release dates
# ---------------------------------------------------------------------------


def release_date_from_cif(cif_file: CIFFile) -> date | None:
    """The earliest revision date of an entry, or None if it has none.

    A missing ``pdbx_audit_revision_history`` category and malformed dates give None.
    """
    try:
        return get_release_date(get_cif_block(cif_file)).date()
    except (KeyError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Record rules
# ---------------------------------------------------------------------------


def _residue_starts(res_id: np.ndarray) -> np.ndarray:
    """Indices where the residue ID changes (a residue per run of equal IDs)."""
    if len(res_id) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(np.r_[True, res_id[1:] != res_id[:-1]])


def _single_residue_mask(
    res_id: np.ndarray,
    res_name: np.ndarray,
    occupancy: np.ndarray,
    coord: np.ndarray,
) -> np.ndarray:
    """Atom mask that keeps one residue name per residue ID.

    For a residue ID with several residue names (microheterogeneity), keeps the
    atoms of the name with the highest mean occupancy over its atoms with finite
    coordinates and occupancy (rounded to 4 decimals); a name without such atoms
    scores lowest, and ties go to the first name in atom order. Atoms of a residue
    ID are expected to be consecutive.

    Args:
        res_id (np.ndarray):
            Residue ID per atom.
        res_name (np.ndarray):
            Residue name per atom.
        occupancy (np.ndarray):
            Occupancy per atom.
        coord (np.ndarray):
            Coordinates, shape (n_atoms, 3).

    Returns:
        np.ndarray:
            Bool mask over the atoms; all True if no residue ID has two names.
    """
    n_atoms = len(res_id)
    mask = np.ones(n_atoms, dtype=bool)
    if n_atoms < 2:
        return mask
    same_residue = res_id[1:] == res_id[:-1]
    name_changes = np.flatnonzero(same_residue & (res_name[1:] != res_name[:-1])) + 1
    if len(name_changes) == 0:
        return mask

    starts = np.flatnonzero(np.r_[True, ~same_residue])
    ends = np.r_[starts[1:], n_atoms]
    has_coord = ~np.isnan(coord).any(axis=1)
    valid = has_coord & np.isfinite(occupancy)

    for residue in np.unique(np.searchsorted(starts, name_changes, side="right") - 1):
        start, end = starts[residue], ends[residue]
        names = res_name[start:end]
        best_name, best_score = None, -np.inf
        for name in dict.fromkeys(names.tolist()):
            selected = valid[start:end] & (names == name)
            score = (
                round(float(occupancy[start:end][selected].mean()), 4)
                if selected.any()
                else -np.inf
            )
            if best_name is None or score > best_score:
                best_name, best_score = name, score
        mask[start:end] = names == best_name
    return mask


def select_single_residue_per_res_id(
    atom_array_chain: AtomArray[Any],
) -> AtomArray[Any]:
    """The chain with one residue name per residue ID (see ``_single_residue_mask``)."""
    return atom_array_chain[
        _single_residue_mask(
            atom_array_chain.res_id,
            atom_array_chain.res_name,
            atom_array_chain.occupancy,
            atom_array_chain.coord,
        )
    ]


def _chain_sequence(
    res_id: np.ndarray,
    res_name: np.ndarray,
    occupancy: np.ndarray,
    coord: np.ndarray,
    letters: OneLetterTable,
) -> tuple[str, np.ndarray, np.ndarray]:
    """Rules R3-R5 on the fields of one chain: the sequence, the mask of the kept
    atoms and the starts of the kept residues."""
    starts = _residue_starts(res_id)
    n_res = len(starts)
    if n_res == 0:
        raise ChainRuleError("empty_chain")
    if not np.array_equal(res_id[starts], np.arange(1, n_res + 1)):
        raise ChainRuleError(
            "noncontiguous_res_id", f"residue IDs {res_id[starts][:10].tolist()}..."
        )

    keep = _single_residue_mask(res_id, res_name, occupancy, coord)
    starts_kept = starts if keep.all() else _residue_starts(res_id[keep])
    names = res_name[keep][starts_kept]
    unique_names, inverse = np.unique(names, return_inverse=True)
    name_letters = np.array(
        [letters.get(str(name), UNKNOWN_LETTER) for name in unique_names]
    )
    sequence = "".join(name_letters[inverse].tolist())
    return sequence, keep, starts_kept


def chain_sequence_from_atom_array(
    atom_array_chain: AtomArray[Any], letters: OneLetterTable
) -> str:
    """The record sequence of a cleaned chain (one letter per residue ID).

    Raises:
        ChainRuleError:
            If the chain is empty or its residue IDs are not 1..N.
    """
    return _chain_sequence(
        atom_array_chain.res_id,
        atom_array_chain.res_name,
        atom_array_chain.occupancy,
        atom_array_chain.coord,
        letters,
    )[0]


def _single_value(values: np.ndarray, reason: str, what: str) -> Any:
    unique = np.unique(values)
    if len(unique) != 1:
        raise ChainRuleError(reason, f"{what} {unique[:10].tolist()}")
    return unique[0]


def _record_from_fields(
    pdb_id: str,
    label: str,
    *,
    chain_id: np.ndarray,
    auth_asym_id: np.ndarray,
    res_id: np.ndarray,
    res_name: np.ndarray,
    coord: np.ndarray,
    occupancy: np.ndarray,
    entity_id: np.ndarray,
    molecule_type_id: np.ndarray,
    release_date: date,
    has_array: bool,
    has_mmcif: bool,
    letters: OneLetterTable,
) -> TemplateChainMetadata:
    """Rules R1-R5 on the fields of one chain (shared by every record producer)."""
    if len(chain_id) == 0:
        raise ChainRuleError("empty_chain")
    labels = np.unique(chain_id)
    if len(labels) != 1 or labels[0] != label:
        raise ChainRuleError(
            "label_mismatch", f"label {label!r}, chain IDs {labels[:10].tolist()}"
        )
    auth = str(_single_value(auth_asym_id, "multi_auth", "author chain IDs"))
    if not auth:
        raise ChainRuleError("multi_auth", "empty author chain ID")
    entity = int(_single_value(entity_id, "multi_entity", "entity IDs"))
    molecule_type = int(
        _single_value(molecule_type_id, "multi_moltype", "molecule types")
    )

    sequence, keep, starts_kept = _chain_sequence(
        res_id, res_name, occupancy, coord, letters
    )
    resolved = np.logical_or.reduceat(~np.isnan(coord[keep, 0]), starts_kept)
    resolved.setflags(write=False)

    return TemplateChainMetadata(
        pdb_id=pdb_id.lower(),
        auth_chain_id=auth,
        label_chain_id=str(label),
        release_date=release_date,
        sequence_bytes=sequence.encode("ascii"),
        resolved=resolved,
        has_array=has_array,
        has_mmcif=has_mmcif,
        entity_id=entity,
        molecule_type=molecule_type,
    )


def build_entry_metadata_from_arrays(
    array_path: Path, release_date: date, letters: OneLetterTable
) -> TemplateChainMetadata:
    """The record of a chain from its structure array file.

    Reads only the fields a record needs from ``<pdb>/<pdb>_<label>.npz``, without
    building an AtomArray. The PDB ID is the parent directory's name and the label
    the file stem without the ``<pdb>_`` prefix.

    Args:
        array_path (Path):
            The chain's array file.
        release_date (date):
            The entry's release date.
        letters (OneLetterTable):
            The one-letter table.

    Returns:
        TemplateChainMetadata:
            The record, with ``has_array=True`` and ``has_mmcif=False``; callers set
            ``has_mmcif`` (``dataclasses.replace``).

    Raises:
        ChainRuleError:
            If the file name or the chain breaks a record rule.
    """
    array_path = Path(array_path)
    entry = array_path.parent.name
    prefix = f"{entry}_"
    stem = array_path.name.removesuffix(".npz")
    if not stem.startswith(prefix) or stem == prefix:
        raise ChainRuleError(
            "label_mismatch", f"{array_path.name} does not start with {prefix!r}"
        )
    with np.load(array_path, allow_pickle=False) as npz:
        missing = [field for field in _ARRAY_FIELDS if field not in npz.files]
        if missing:
            raise ValueError(f"{array_path} lacks the annotations {missing}")
        fields = {field: npz[field] for field in _ARRAY_FIELDS}
    return _record_from_fields(
        entry,
        stem[len(prefix) :],
        release_date=release_date,
        has_array=True,
        has_mmcif=False,
        letters=letters,
        **fields,
    )


# ---------------------------------------------------------------------------
# Entry builder
# ---------------------------------------------------------------------------


def _has_auth_label_collision(cif_file: CIFFile, atom_array: AtomArray[Any]) -> bool:
    """R6: whether author -> label is not a bijection over the polymer chains."""
    block = get_cif_block(cif_file)
    if "pdbx_poly_seq_scheme" in block:
        scheme = block["pdbx_poly_seq_scheme"]
        pairs = set(
            zip(
                scheme["asym_id"].as_array(str).tolist(),
                scheme["pdb_strand_id"].as_array(str).tolist(),
            )
        )
    else:
        polymer = atom_array.get_annotation("molecule_type_id") != MoleculeType.LIGAND
        pairs = set(
            zip(
                atom_array.chain_id[polymer].tolist(),
                atom_array.get_annotation("auth_asym_id")[polymer].tolist(),
            )
        )

    labels_of_auth = defaultdict(set)
    auths_of_label = defaultdict(set)
    for label, auth in pairs:
        labels_of_auth[auth].add(label)
        auths_of_label[label].add(auth)
    return any(len(labels) > 1 for labels in labels_of_auth.values()) or any(
        len(auths) > 1 for auths in auths_of_label.values()
    )


def _chain_indices(chain_id: np.ndarray) -> dict[str, np.ndarray]:
    """Ascending atom indices per chain ID, in order of first appearance.

    Indexing with them selects the same atoms in the same order as a boolean chain
    mask, but takes memory and time linear in the number of atoms instead of chains
    times atoms (entries with thousands of chains).
    """
    unique, first, inverse = np.unique(chain_id, return_index=True, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.cumsum(np.bincount(inverse, minlength=len(unique)))
    groups = np.split(order, bounds[:-1])
    return {
        str(unique[code]): groups[code] for code in np.argsort(first, kind="stable")
    }


def build_entry_metadata_from_cif(
    cif_path: Path, ccd: CCDLike, letters: OneLetterTable
) -> tuple[dict[str, TemplateChainMetadata], dict[str, AtomArray[Any]]]:
    """The records and cleaned chains, by label chain ID, of the protein chains of an
    mmCIF file (``has_array=False``, ``has_mmcif=True``).

    The protein chains are cleaned as template structures are cleaned. An entry that
    fails to parse or clean, has no release date or breaks R6 gets no records; a
    chain that breaks R1-R3 is skipped.
    """
    # Imported here: the template structure module depends on this one's users
    from openfold3.core.data.primitives.structure.template import (
        clean_template_atom_array,
    )

    cif_path = Path(cif_path)
    pdb_id = cif_path.name.split(".")[0].lower()
    records: dict[str, TemplateChainMetadata] = {}
    chains: dict[str, AtomArray[Any]] = {}

    try:
        parsed = parse_mmcif(cif_path)
    except Exception as e:
        logger.debug(f"{cif_path} cannot be parsed: {type(e).__name__}: {e}")
        return records, chains
    if isinstance(parsed, SkippedStructure):
        return records, chains
    cif_file, atom_array = parsed

    release_date = release_date_from_cif(cif_file)
    if release_date is None or _has_auth_label_collision(cif_file, atom_array):
        return records, chains

    protein = atom_array.molecule_type_id == MoleculeType.PROTEIN
    if not protein.any():
        return records, chains
    parsed_chains = _chain_indices(atom_array.chain_id[protein])
    parsed_protein = atom_array[protein]

    # Only the protein chains are cleaned, one chain at a time as the template slots
    # clean them: a ligand or nucleic acid component missing from the CCD cannot drop
    # the protein chains. Cleaning chain by chain also keeps the cost linear in the
    # number of atoms; adding the unresolved residues of a whole assembly at once
    # costs segments times atoms (entries with thousands of chains).
    cleaned_chains = {}
    try:
        for label, parsed_index in parsed_chains.items():
            cleaned_chains[label] = clean_template_atom_array(
                parsed_protein[parsed_index], cif_file, None, ccd
            )
    except Exception as e:
        logger.debug(f"{cif_path} cannot be cleaned: {type(e).__name__}: {e}")
        return records, chains

    for label, chain in cleaned_chains.items():
        if len(chain) == 0:
            continue
        try:
            records[label] = _record_from_fields(
                pdb_id,
                label,
                **{field: getattr(chain, field) for field in _ARRAY_FIELDS},
                release_date=release_date,
                has_array=False,
                has_mmcif=True,
                letters=letters,
            )
        except ChainRuleError:
            continue
        chains[label] = chain
    return records, chains


# ---------------------------------------------------------------------------
# Index builder job and writer
# ---------------------------------------------------------------------------


class IndexEntryTask(NamedTuple):
    """One entry of an index build (see ``build_index_entry``)."""

    pdb_id: str
    cif_path: Path
    structure_array_directory: Path
    ccd_path: Path


class IndexEntryResult(NamedTuple):
    """One entry's index rows (a record and a label pointer per chain) and its
    release date (None without records)."""

    pdb_id: str
    rows: list[tuple[str, bytes]]
    release_date: date | None


@functools.cache
def _builder_ccd(path: Path) -> Any:
    """The CCD SQLite of a builder process (opened once per process)."""
    from openfold3.core.data.io.structure.ccd_sqlite import SQLiteCCD

    return SQLiteCCD(path)


def _index_rows(md: TemplateChainMetadata) -> list[tuple[str, bytes]]:
    """The record row and the label pointer row of a chain."""
    return [
        (author_key(md.pdb_id, md.auth_chain_id), encode_record(md)),
        (label_key(md.pdb_id, md.label_chain_id), md.auth_chain_id.encode("ascii")),
    ]


def build_index_entry(task: IndexEntryTask) -> IndexEntryResult:
    """Builds the arrays and index rows of one mirror entry.

    Parses and cleans the entry once, writes each recorded protein chain to
    ``<structure_array_directory>/<pdb>/<pdb>_<label>.npz`` (plus
    ``chain_id_to_moltype.npz``), and returns the chains' index rows.

    Runs in builder worker processes; the CCD SQLite is opened once per process.
    """
    ccd = _builder_ccd(task.ccd_path)
    records, chains = build_entry_metadata_from_cif(task.cif_path, ccd, ccd.letters)
    rows: list[tuple[str, bytes]] = []
    written: dict[str, Any] = {}
    pdb_id = task.pdb_id.lower()
    entry_directory = Path(task.structure_array_directory) / pdb_id

    release_date = None
    for label, record in records.items():
        release_date = record.release_date
        chain = chains[label]
        entry_directory.mkdir(parents=True, exist_ok=True)
        write_atomarray_to_npz(chain, entry_directory / f"{pdb_id}_{label}.npz")
        written[label] = chain.get_annotation("molecule_type_id")[0]
        rows.extend(_index_rows(dataclasses.replace(record, has_array=True)))

    if written:
        np.savez_compressed(
            entry_directory / "chain_id_to_moltype.npz",
            chain_id_to_mol_type=np.asanyarray(written),
        )

    return IndexEntryResult(pdb_id=pdb_id, rows=rows, release_date=release_date)


def write_template_metadata_sqlite(
    rows: Iterable[TemplateChainMetadata | tuple[str, bytes]],
    path: Path,
    *,
    info: TemplateMetadataInfo,
    letters: Mapping[str, str],
    overwrite: bool = False,
) -> None:
    """Writes a template metadata index.

    The file is built under a temporary name and moved into place once complete.

    Args:
        rows (Iterable[TemplateChainMetadata | tuple[str, bytes]]):
            Records, or encoded ``(key, data)`` rows (``a/`` records and ``l/``
            pointers). Sorted by key here.
        path (Path):
            Destination.
        info (TemplateMetadataInfo):
            The meta row.
        letters (Mapping[str, str]):
            The one-letter table the records were built with.
        overwrite (bool):
            Whether to replace an existing file. Use only for files no other process
            reads (the run-local index of an inference run).

    Raises:
        FileExistsError:
            If ``path`` exists and ``overwrite`` is False.
        sqlite3.IntegrityError:
            If two rows share a key.
    """
    kv: list[tuple[str, bytes]] = []
    for row in rows:
        if isinstance(row, TemplateChainMetadata):
            kv.extend(_index_rows(row))
        else:
            key, data = row
            kv.append((key, bytes(data)))
    table = {k: v for k, v in sorted(letters.items()) if v != UNKNOWN_LETTER}
    kv.append((LETTERS_KEY, json.dumps(table, separators=(",", ":")).encode()))
    kv.append((META_KEY, info.to_json()))
    kv.sort(key=itemgetter(0))

    write_sqlite_kv(path, kv, page_size=_PAGE_SIZE, overwrite=overwrite)
