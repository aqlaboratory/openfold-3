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

"""The log message on what became of a template alignment's hits at inference: how
many were selected, why the others were dropped and where the alignment came from."""

from __future__ import annotations

import dataclasses
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from openfold3.core.data.primitives.sequence.template_hit_filter import (
    EvalStage,
    RejectReason,
    RepScanState,
)

if TYPE_CHECKING:
    from openfold3.projects.of3_all_atom.config.inference_query_format import (
        TemplateAlignmentOrigin,
    )


class SkipReason(StrEnum):
    """Why a usable hit was not selected. Unlike a ``RejectReason`` it depends on the
    run's cutoff or on the other hits, so the filter does not store it."""

    AFTER_CUTOFF = "after_cutoff"
    DUPLICATE = "duplicate"


#: Why a hit of an alignment is not among the selected ones
DropReason = RejectReason | SkipReason

REJECT_REASON_TEXT = {
    RejectReason.MALFORMED_ROW: "row cannot be read",
    RejectReason.BAD_DESCRIPTION: "name or description cannot be read",
    RejectReason.NON_PROTEIN: "not a protein",
    RejectReason.LENGTH_MISMATCH: "residue count differs from the hit's span",
    RejectReason.TOO_SHORT: "too short",
    RejectReason.SUBSEQUENCE: "copy of the query sequence",
    RejectReason.NO_METADATA: "structure not found or unusable",
    RejectReason.NO_STRUCTURE: "structure file unavailable",
    RejectReason.MAPPING_ERROR: "Kalign alignment failed",
    RejectReason.NOT_VALID: "too few resolved residues",
    RejectReason.LOW_COVERAGE: "covers too little of the query",
    RejectReason.ROW_ERROR: "unexpected error",
}

#: Queries named in a message; the others are counted
MAX_NAMED_QUERIES = 3


@dataclasses.dataclass(frozen=True, slots=True)
class TemplateHitReport:
    """The outcome of scanning one alignment (picklable).

    ``n_hits`` is None if the scan stopped before the end of the alignment.
    ``dropped`` counts the dropped hits by reason. ``resolve_limit`` is the limit on
    resolved structures if the scan reached it. ``problem`` says what kept the scan
    from reading the whole alignment; the hits read before it are used, unless it
    ``failed``.
    ``traceback`` is that of an unexpected error.
    """

    n_selected: int
    dropped: Mapping[DropReason, int]
    n_hits: int | None
    n_realigned: int = 0
    resolve_limit: int | None = None
    problem: str | None = None
    failed: bool = False
    timed_out: bool = False
    traceback: str | None = None

    @property
    def n_examined(self) -> int:
        return self.n_selected + sum(self.dropped.values())


def count_hits(
    state: RepScanState, cutoff: date | None
) -> tuple[int, Counter[DropReason]]:
    """The number of selected hits and the dropped ones by reason, of a state scanned
    once with ``cutoff``."""
    dropped: Counter[DropReason] = Counter()
    selected: set[bytes | None] = set()
    # A copy: after a timeout the scan may still be running
    for e in list(state.evals):
        if e is None:
            continue
        if isinstance(e, RejectReason):
            dropped[e] += 1
        elif e.stage == EvalStage.FULL:
            if e.dedup_key in selected:
                dropped[SkipReason.DUPLICATE] += 1
            selected.add(e.dedup_key)
        elif (
            cutoff is not None
            and e.metadata is not None
            and e.metadata.release_date > cutoff
        ):
            dropped[SkipReason.AFTER_CUTOFF] += 1
    return len(selected), dropped


def _chains_label(chains: Mapping[str, Sequence[str]]) -> str:
    """``chains A, B of query q``, for the first queries."""
    names = [
        f"chain{'s' if len(ids) > 1 else ''} {', '.join(ids)} of query {query}"
        for query, ids in list(chains.items())[:MAX_NAMED_QUERIES]
    ]
    n_more = len(chains) - len(names)
    if n_more:
        names.append(f"and {n_more} more {'query' if n_more == 1 else 'queries'}")
    return "; ".join(names)


def _headline(report: TemplateHitReport, chains: str) -> str:
    examined, total = report.n_examined, report.n_hits
    if report.n_selected:
        of_total = "" if total is None else f" of {total}"
        return (
            f"Templates for {chains}: {report.n_selected} selected from the first "
            f"{examined}{of_total} hits."
        )
    if total == 0:
        return f"No templates for {chains}: the alignment has no hits."
    if report.failed:
        return f"No templates for {chains}: the alignment could not be used."
    if report.timed_out:
        return (
            f"No templates found before the time limit for {chains}: none of the "
            f"hits read so far ({examined}) could be used."
        )
    if examined == 1:
        return f"No templates for {chains}: the only hit could not be used."
    return f"No templates for {chains}: none of the {examined} hits could be used."


def _level(report: TemplateHitReport) -> int:
    if report.traceback is not None:
        return logging.ERROR
    if report.problem is not None or (report.n_selected == 0 and report.n_hits != 0):
        return logging.WARNING
    return logging.INFO


def _source(
    report: TemplateHitReport, *, origin: TemplateAlignmentOrigin, is_m8: bool
) -> str:
    if report.failed:
        return str(origin)
    if is_m8:
        return f"{origin}; hits aligned to the query by OpenFold3 with Kalign"
    source = f"{origin}; hits aligned as in the file"
    if report.n_realigned == 1:
        source += "; 1 hit realigned to its structure with Kalign"
    elif report.n_realigned:
        source += f"; {report.n_realigned} hits realigned to their structures with "
        source += "Kalign"
    return source


def _dropped(dropped: Mapping[DropReason, int], cutoff: date | None) -> str:
    parts = []
    for reason, n in sorted(dropped.items(), key=lambda item: -item[1]):
        if isinstance(reason, RejectReason):
            text = f"{REJECT_REASON_TEXT[reason]} ({reason})"
        elif reason is SkipReason.AFTER_CUTOFF:
            text = f"released after {cutoff}"
        else:
            text = "same as an earlier hit"
        parts.append(f"{n} {text}")
    return ", ".join(parts)


def log_hit_report(
    logger: logging.Logger,
    report: TemplateHitReport,
    *,
    chains: Mapping[str, Sequence[str]],
    path: Path,
    origin: TemplateAlignmentOrigin,
    is_m8: bool,
    cutoff: date | None,
) -> None:
    """Logs the outcome of an alignment, in one message: an error with its traceback
    if the scan failed unexpectedly, a warning if there was another problem or the
    alignment had hits and none could be used, else at info level.

    Args:
        logger: The logger to write to.
        report: The outcome of the scan.
        chains: The chain IDs using the alignment, by query name.
        path: The alignment or hit table.
        origin: Where the file comes from.
        is_m8: Whether the file is a hit table, which has no alignments.
        cutoff: The release date cutoff of the scan.
    """
    lines = [_headline(report, _chains_label(chains)), f"  Alignment: {path}"]
    source = _source(report, origin=origin, is_m8=is_m8)
    lines.append(f"  Source: {source}")
    if report.problem is not None:
        lines.append(f"  Problem: {report.problem}")
    if report.dropped:
        lines.append(f"  Dropped: {_dropped(report.dropped, cutoff)}")
    if report.resolve_limit is not None:
        lines.append(
            "  Structures of later hits were not looked up: "
            "template_preprocessor_settings.max_prepare_resolves "
            f"({report.resolve_limit}) was reached"
        )
    if report.traceback is not None:
        lines.append(report.traceback.rstrip())
    logger.log(_level(report), "%s", "\n".join(lines))
