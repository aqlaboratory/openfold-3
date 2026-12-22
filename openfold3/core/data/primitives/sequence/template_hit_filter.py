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

"""Online selection of template hits from a template alignment.

Hit rows are walked in file order until ``max_hits`` usable, distinct templates are
found. A row is rejected for the first failing check, in ``RejectReason`` order; the
release-date cutoff (F1) is checked after the metadata lookup and before the mapping,
and a row repeating the query-projected sequence of a selected one is skipped (F6).

Rows are evaluated lazily and only as far as needed. Evaluations do not depend on the
cutoff or on ``max_hits``, so a ``RepScanState`` keeps them for later calls and the
alignment is read incrementally. A bad row is rejected; it never fails the alignment.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import sqlite3
from collections.abc import Callable
from datetime import date
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import cast

import numpy as np

from openfold3.core.data.io.sequence.template_alignment.base import (
    HIT_NAME,
    LENGTH_TOKEN,
    AlignmentErrorReason,
    AlignmentReader,
    AlignmentReadError,
    AlignmentSource,
    HitRow,
)
from openfold3.core.data.io.structure.template_metadata import (
    StructureMode,
    TemplateChainMetadata,
    TemplateMetadataIndex,
    structure_available,
)
from openfold3.core.data.primitives.sequence.template_realign import (
    TemplateMappingError,
    realign_hit_to_structure,
)
from openfold3.core.data.primitives.structure.template import TemplateCandidate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reasons, stages, errors
# ---------------------------------------------------------------------------


class RejectReason(StrEnum):
    """Why a hit row was rejected, as stored in ``RepScanState.evals``.

    Listed in the order the stages check them. Every row is rejected for the first
    check that fails in this order.
    """

    # Stage CHEAP: the row's own bytes and the query
    MALFORMED_ROW = "malformed_row"  # the reader flagged the row (HitRow.defect)
    BAD_DESCRIPTION = "bad_description"  # name or length: token does not parse
    NON_PROTEIN = "non_protein"  # mol: tag other than protein
    LENGTH_MISMATCH = "length_mismatch"  # residue count != end - start + 1
    TOO_SHORT = "too_short"  # F3
    SUBSEQUENCE = "subsequence"  # F2
    # Stage METADATA: the metadata index
    NO_METADATA = "no_metadata"  # no record of the chain
    NO_STRUCTURE = "no_structure"  # the record's structure is not loadable here
    # Stage FULL: the residue mapping
    MAPPING_ERROR = "mapping_error"  # realignment failed
    NOT_VALID = "not_valid"  # empty mapping, or F4
    LOW_COVERAGE = "low_coverage"  # F5
    # Any stage
    ROW_ERROR = "row_error"  # unexpected exception while evaluating the row


class EvalStage(IntEnum):
    """The evaluation stages of a hit row, cheapest first."""

    CHEAP = 1
    METADATA = 2
    FULL = 3


class QueryMismatchError(Exception):
    """The alignment's query does not match the query chain's sequence."""


#: Exceptions that are never turned into a ROW_ERROR reject
_PROPAGATE = (sqlite3.Error, OSError)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class TemplateHitFilterSettings:
    """Which hit rows are usable templates (``template.filter``); None disables a
    check. Rows tagged ``mol:`` other than protein are always rejected and
    duplicates (F6) always skipped.

    - ``max_subsequence_ratio``: F2, reject an exact substring of the query longer
      than this fraction of it.
    - ``min_hit_length``: F3, reject a hit with fewer residues.
    - ``min_align_ratio``: F5, reject a hit mapping at most this fraction of the
      query.
    - ``min_resolved_fraction``: F4, reject a hit unless one of its mapped residues
      is resolved and the resolved ones are at least this fraction of them.
    """

    max_subsequence_ratio: float | None = 0.95
    min_hit_length: int | None = 10
    min_align_ratio: float | None = 0.1
    min_resolved_fraction: float = 0.10


#: Hit rows read first; each further read doubles the rows read so far
INITIAL_ROWS = 256


# ---------------------------------------------------------------------------
# Hit description
# ---------------------------------------------------------------------------

# e.g. "[subseq from] mol:protein length:951  RNA polymerase"
_MOL_TOKEN = re.compile(r"(?:^|\s)mol:(?P<mol>\S+)")


@dataclasses.dataclass(frozen=True, slots=True)
class HitDescription:
    """A hit row's name and description: the chain, its 1-based inclusive seqres
    span ``start..end``, the seqres length (``length:``) and the ``mol:`` tag (True
    for protein, None without one)."""

    pdb_id: str
    auth_chain_id: str
    start: int
    end: int
    full_length: int
    is_protein: bool | None


def parse_hit_description(name: str, description: str) -> HitDescription | None:
    """The fields of a hit row; None if the name or the ``length:`` token does not
    parse."""
    name_match = HIT_NAME.fullmatch(name)
    if name_match is None:
        return None
    length_match = LENGTH_TOKEN.search(description)
    if length_match is None:
        return None
    mol_match = _MOL_TOKEN.search(description)
    return HitDescription(
        pdb_id=name_match["pdb_id"],
        auth_chain_id=name_match["chain_id"],
        start=int(name_match["start"]),
        end=int(name_match["end"]),
        full_length=int(length_match["n"]),
        is_protein=None if mol_match is None else mol_match["mol"] == "protein",
    )


# ---------------------------------------------------------------------------
# Residue mapping
# ---------------------------------------------------------------------------

_IS_UPPER = np.zeros(256, dtype=bool)
_IS_UPPER[ord("A") : ord("Z") + 1] = True
_IS_LOWER = np.zeros(256, dtype=bool)
_IS_LOWER[ord("a") : ord("z") + 1] = True
_GAP = ord("-")


def _walk(aligned: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of 0-based (query index, hit residue index) of a row in A3M form.

    ``-`` advances the query, a lowercase letter (insertion) advances the hit, an
    uppercase letter pairs the two and advances both.
    """
    row = np.frombuffer(aligned, dtype=np.uint8)
    upper = _IS_UPPER[row]
    query_index = np.cumsum(upper | (row == _GAP), dtype=np.int64) - 1
    hit_index = np.cumsum(upper | _IS_LOWER[row], dtype=np.int64) - 1
    return query_index[upper], hit_index[upper]


def _needs_realignment(
    hit_residues: bytes, hit: HitDescription, structure_sequence: bytes
) -> bool:
    """Whether the hit's seqres span does not locate its residues in the structure."""
    return hit_residues != structure_sequence[
        hit.start - 1 : hit.end
    ] and hit.full_length != len(structure_sequence)


def query_to_hit_mapping(
    aligned: bytes, hit: HitDescription, structure_sequence: bytes
) -> np.ndarray:
    """0-based ``(query index, structure index)`` pairs of a hit row in A3M form.

    Uppercase letters pair a query column with the next hit residue (``start..end``
    of the seqres sequence). The hit index is shifted by ``start - 1`` when the
    structure sequence has the hit's residues there or the seqres and structure
    lengths agree; otherwise the hit is realigned to the structure with Kalign and
    query residues whose hit residue is unpaired are dropped.

    Raises:
        TemplateMappingError: if the realignment fails.
    """
    query_index, hit_index = _walk(aligned)
    offset = hit.start - 1
    hit_residues = aligned.upper().replace(b"-", b"")
    if _needs_realignment(hit_residues, hit, structure_sequence):
        pairs = realign_hit_to_structure(hit_residues, structure_sequence)
        hit_to_structure = np.full(len(hit_residues), -1, dtype=np.int64)
        hit_to_structure[pairs[:, 0]] = pairs[:, 1]
        structure_index = hit_to_structure[hit_index]
        paired = structure_index >= 0
        return np.stack([query_index[paired], structure_index[paired]], axis=1)
    return np.stack([query_index, hit_index + offset], axis=1)


# ---------------------------------------------------------------------------
# Scan state
# ---------------------------------------------------------------------------

#: Estimated bytes per held hit row beyond its aligned bytes and its name and
#: description strings, per row evaluation and per evaluation slot without an
#: evaluation object (``RepScanState.nbytes``)
ROW_NBYTES_OVERHEAD = 96
EVAL_NBYTES = 200
EVAL_SLOT_NBYTES = 8


def _row_nbytes(row: HitRow) -> int:
    return len(row.aligned) + len(row.name) + len(row.description) + ROW_NBYTES_OVERHEAD


def _alignment_label(source: AlignmentSource) -> str:
    """The alignment's name in messages: its file, or ``<store>:<key>`` for an entry
    of an alignment store."""
    if source.key is None:
        return str(source.path)
    return f"{source.path}:{source.key}"


@dataclasses.dataclass(slots=True)
class RowEvaluation:
    """A hit row no stage has rejected yet: the highest stage passed and what each
    stage produced (``hit``; ``metadata``; the read-only 1-based ``idx_map`` and the
    ``dedup_key``, the template letter per query position, ``-`` where unmapped)."""

    name: str
    stage: EvalStage
    hit: HitDescription
    metadata: TemplateChainMetadata | None = None
    idx_map: np.ndarray | None = None
    dedup_key: bytes | None = None


@dataclasses.dataclass(slots=True)
class RepScanState:
    """The scan of one alignment for one query (built by ``new_rep_scan_state``).

    Position ``i`` of ``rows`` and ``evals`` is hit row ``i + 1``. A row is dropped
    (None) once it is rejected or fully evaluated; its eval is None (not evaluated),
    the evaluation so far, or the reject reason. ``nbytes`` estimates the memory
    held; ``n_realigned`` counts the rows realigned to their structure. Valid against
    one metadata index only.
    """

    source: AlignmentSource
    query_sequence: str
    query_bytes: bytes
    n_match_columns: int
    rows_consumed: int
    exhausted: bool
    truncated_at: int | None
    rows: list[HitRow | None]
    evals: list[RowEvaluation | RejectReason | None]
    nbytes: int
    n_realigned: int = 0


def new_rep_scan_state(
    reader: AlignmentReader, query_sequence: str | None
) -> RepScanState:
    """Starts the scan of an alignment; the caller keeps and closes the reader.

    With a query row, ``Q`` is its sequence and a given ``query_sequence`` must equal
    it (case-insensitively). Without one, ``Q`` is ``query_sequence`` uppercased and
    the first rows are read to learn ``L`` (the match-column count), which must equal
    ``len(Q)``.

    Raises:
        QueryMismatchError: if the query does not match, or is not ASCII.
        AlignmentReadError: without a query row and query sequence, if ``L`` is 0,
            or from the read.
    """
    query_row = reader.query
    label = _alignment_label(reader.source)
    rows: list[HitRow] = []
    if query_row is not None:
        query = query_row.sequence
        n_match_columns = query_row.n_match_columns
        if query_sequence is not None and query_sequence.upper() != query:
            raise QueryMismatchError(
                f"{label}: the alignment's query row differs from the "
                "query chain's sequence"
            )
    else:
        if query_sequence is None:
            raise AlignmentReadError(
                AlignmentErrorReason.NO_QUERY_ROW,
                f"{label}: no query row and no query sequence",
            )
        query = query_sequence.upper()
        rows = reader.read(INITIAL_ROWS)
        if rows:
            n_match_columns = reader.n_match_columns  # type: ignore[assignment]
        else:
            # No hit rows: nothing to map, the scan is over
            n_match_columns = len(query)
        if len(query) != n_match_columns:
            raise QueryMismatchError(
                f"{label}: query sequence of length {len(query)} for "
                f"{n_match_columns} match columns"
            )
    if n_match_columns < 1:
        raise AlignmentReadError(
            AlignmentErrorReason.QUERY_LENGTH,
            f"{label}: alignment has no match columns",
        )
    try:
        query_bytes = query.encode("ascii")
    except UnicodeEncodeError:
        raise QueryMismatchError(f"{label}: query sequence is not ASCII") from None
    return RepScanState(
        source=reader.source,
        query_sequence=query,
        query_bytes=query_bytes,
        n_match_columns=n_match_columns,
        rows_consumed=reader.rows_consumed,
        exhausted=reader.exhausted,
        truncated_at=reader.truncated_at,
        rows=list(rows),
        evals=[None] * len(rows),
        nbytes=sum(_row_nbytes(row) for row in rows) + EVAL_SLOT_NBYTES * len(rows),
    )


def candidate_from_evaluation(e: RowEvaluation, row_index: int) -> TemplateCandidate:
    """The template candidate of a fully evaluated row."""
    md = e.metadata
    if e.stage < EvalStage.FULL or md is None or e.idx_map is None:
        raise ValueError(f"row {row_index} ({e.name!r}) is not fully evaluated")
    return TemplateCandidate(
        template_id=f"{md.pdb_id}_{md.label_chain_id}",
        pdb_id=md.pdb_id,
        auth_chain_id=md.auth_chain_id,
        label_chain_id=md.label_chain_id,
        row_index=row_index,
        release_date=md.release_date,
        idx_map=e.idx_map,
        hit_name=e.name,
    )


# ---------------------------------------------------------------------------
# The filter
# ---------------------------------------------------------------------------


class TemplateHitFilter:
    """Selects the usable, distinct template hits of an alignment, lazily.

    ``structure_mode`` is the run's one structure source in training (``"arrays"``
    or ``"cif"``; a record without it is ``NO_STRUCTURE``), None at inference.
    """

    def __init__(
        self,
        settings: TemplateHitFilterSettings,
        *,
        structure_mode: StructureMode | None,
    ) -> None:
        self.settings = settings
        self.structure_mode = structure_mode
        self._logged_row_errors: set[tuple[Path, str | None, type[Exception]]] = set()

    # -- Evaluation ---------------------------------------------------------

    def _ensure(
        self,
        state: RepScanState,
        i: int,
        stage: EvalStage,
        metadata: TemplateMetadataIndex,
    ) -> RowEvaluation | RejectReason:
        """Evaluates row ``i`` of a state up to ``stage``; a completed stage is
        never repeated."""
        e = state.evals[i]
        if isinstance(e, RejectReason) or (e is not None and e.stage >= stage):
            return e
        try:
            return self._advance(state, i, e, stage, metadata)
        except _PROPAGATE:
            raise
        except Exception as exc:
            self._log_row_error(state, i, exc)
            return self._reject(state, i, RejectReason.ROW_ERROR)

    def _advance(
        self,
        state: RepScanState,
        i: int,
        e: RowEvaluation | None,
        stage: EvalStage,
        metadata: TemplateMetadataIndex,
    ) -> RowEvaluation | RejectReason:
        # Held until the row is rejected or fully evaluated
        row = cast(HitRow, state.rows[i])
        if e is None:
            hit = self._cheap(row, state)
            if isinstance(hit, RejectReason):
                return self._reject(state, i, hit)
            e = RowEvaluation(name=row.name, stage=EvalStage.CHEAP, hit=hit)
            state.evals[i] = e
            state.nbytes += EVAL_NBYTES - EVAL_SLOT_NBYTES

        if stage >= EvalStage.METADATA and e.stage < EvalStage.METADATA:
            md = metadata.get_by_author_chain(e.hit.pdb_id, e.hit.auth_chain_id)
            if md is None:
                return self._reject(state, i, RejectReason.NO_METADATA)
            if not structure_available(md, self.structure_mode):
                return self._reject(state, i, RejectReason.NO_STRUCTURE)
            e.metadata = md
            e.stage = EvalStage.METADATA

        if stage >= EvalStage.FULL and e.stage < EvalStage.FULL:
            reason = self._full(e, row, state)
            if reason is not None:
                return self._reject(state, i, reason)
            e.stage = EvalStage.FULL
            state.rows[i] = None
            state.nbytes += e.idx_map.nbytes + len(e.dedup_key) - _row_nbytes(row)  # type: ignore[union-attr, arg-type, operator]
        return e

    def _reject(
        self, state: RepScanState, i: int, reason: RejectReason
    ) -> RejectReason:
        """Records a rejected row: only its reason is kept."""
        row = state.rows[i]
        if row is not None:
            state.nbytes -= _row_nbytes(row)
            state.rows[i] = None
        if isinstance(state.evals[i], RowEvaluation):
            state.nbytes -= EVAL_NBYTES - EVAL_SLOT_NBYTES
        state.evals[i] = reason
        return reason

    def _cheap(self, row: HitRow, state: RepScanState) -> HitDescription | RejectReason:
        """The checks on the row's own bytes and the query."""
        settings = self.settings
        aligned = row.aligned
        if row.defect is not None:
            return RejectReason.MALFORMED_ROW
        hit = parse_hit_description(row.name, row.description)
        if hit is None:
            return RejectReason.BAD_DESCRIPTION
        if hit.is_protein is False:
            return RejectReason.NON_PROTEIN
        n_residues = len(aligned) - aligned.count(b"-")
        if hit.start < 1 or n_residues != hit.end - hit.start + 1:
            return RejectReason.LENGTH_MISMATCH
        if settings.min_hit_length is not None and n_residues < settings.min_hit_length:
            return RejectReason.TOO_SHORT
        if (
            settings.max_subsequence_ratio is not None
            and n_residues / state.n_match_columns > settings.max_subsequence_ratio
            and aligned.upper().replace(b"-", b"") in state.query_bytes
        ):
            return RejectReason.SUBSEQUENCE
        return hit

    def _full(
        self, e: RowEvaluation, row: HitRow, state: RepScanState
    ) -> RejectReason | None:
        """Maps the row and runs the checks on the map (F4, F5); sets ``idx_map`` and
        ``dedup_key`` if the row passes."""
        md = cast(TemplateChainMetadata, e.metadata)
        L = state.n_match_columns
        settings = self.settings
        try:
            pairs = query_to_hit_mapping(row.aligned, e.hit, md.sequence_bytes)
        except TemplateMappingError as err:
            # A systematic realignment failure would otherwise show only as
            # missing templates
            logger.debug(
                "Template hit row %s of %s cannot be mapped: %s",
                row.name,
                _alignment_label(state.source),
                err,
            )
            return RejectReason.MAPPING_ERROR
        hit_residues = row.aligned.upper().replace(b"-", b"")
        if _needs_realignment(hit_residues, e.hit, md.sequence_bytes):
            state.n_realigned += 1
        n_resolved = int(md.resolved[pairs[:, 1]].sum())
        # An empty map has no resolved residue
        if n_resolved == 0 or n_resolved / len(pairs) < settings.min_resolved_fraction:
            return RejectReason.NOT_VALID
        if (
            settings.min_align_ratio is not None
            and len(pairs) / L <= settings.min_align_ratio
        ):
            return RejectReason.LOW_COVERAGE
        key = np.full(L, _GAP, dtype=np.uint8)
        key[pairs[:, 0]] = np.frombuffer(md.sequence_bytes, dtype=np.uint8)[pairs[:, 1]]
        idx_map = pairs + 1
        idx_map.setflags(write=False)
        e.idx_map = idx_map
        e.dedup_key = key.tobytes()
        return None

    def _log_row_error(self, state: RepScanState, i: int, exc: Exception) -> None:
        key = (state.source.path, state.source.key, type(exc))
        if key in self._logged_row_errors:
            return
        self._logged_row_errors.add(key)
        logger.error(
            "Unexpected error evaluating template hit row %d of %s; the row is "
            "skipped (logged once per alignment and error type)",
            i + 1,
            _alignment_label(state.source),
            exc_info=exc,
        )

    # -- Selection ----------------------------------------------------------

    def select(
        self,
        state: RepScanState,
        release_date_cutoff: date | None,
        max_hits: int,
        metadata: TemplateMetadataIndex,
        reader_factory: Callable[[RepScanState], AlignmentReader],
    ) -> list[TemplateCandidate]:
        """Selects up to ``max_hits`` templates released on or before the cutoff, in
        file order.

        Rows are read only when the walk needs more, from ``reader_factory(state)``:
        the open reader the state was read from, past its ``rows_consumed`` rows. They
        are evaluated only as far as needed, extending ``state`` in place. The result
        for a smaller ``max_hits`` is a prefix of the one for a larger. A read error
        propagates and leaves the state as it was before that read.
        """
        out: list[TemplateCandidate] = []
        seen: set[bytes] = set()
        i = 0
        while len(out) < max_hits:
            if i == len(state.rows) and not self._extend(state, reader_factory):
                break
            e = self._ensure(state, i, EvalStage.METADATA, metadata)
            # F1 before the mapping: the row is mapped only for a cutoff it passes
            if not isinstance(e, RejectReason) and (
                release_date_cutoff is None
                or e.metadata.release_date <= release_date_cutoff  # type: ignore[union-attr]
            ):
                e = self._ensure(state, i, EvalStage.FULL, metadata)
                if not isinstance(e, RejectReason) and e.dedup_key not in seen:
                    seen.add(e.dedup_key)  # type: ignore[arg-type]
                    out.append(candidate_from_evaluation(e, row_index=i + 1))
            i += 1
        return out

    def _extend(
        self,
        state: RepScanState,
        reader_factory: Callable[[RepScanState], AlignmentReader],
    ) -> bool:
        """Reads the next rows into the state; False if there are none.

        The state is changed only after the read succeeded.
        """
        if state.exhausted:
            return False
        n_consumed = state.rows_consumed
        # Totals INITIAL_ROWS, then doubles per read
        n = max(INITIAL_ROWS - n_consumed, n_consumed)
        reader = reader_factory(state)
        rows = reader.read(n)
        state.rows.extend(rows)
        state.evals.extend([None] * len(rows))
        state.rows_consumed = reader.rows_consumed
        state.exhausted = reader.exhausted
        state.truncated_at = reader.truncated_at
        state.nbytes += sum(_row_nbytes(r) for r in rows) + EVAL_SLOT_NBYTES * len(rows)
        return len(rows) > 0
