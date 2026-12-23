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

"""Template inputs of inference runs.

At prepare_data (rank 0) every template alignment is scanned with the hit filter, and
the structures of hits the global metadata index cannot serve are read from local
mmCIF files or downloaded into a run-local index; every ``.m8`` hit table is
converted into an alignment. The query set is never modified. Getitem then selects
the templates with the same filter, without network access.
"""

from __future__ import annotations

import dataclasses
import functools
import io
import logging
import multiprocessing as mp
import os
import re
import threading
import traceback
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, cast
from uuid import uuid4

import numpy as np
import pandas as pd
import requests
from biotite.database import RequestError, rcsb
from biotite.structure import AtomArray
from func_timeout import func_timeout
from func_timeout.exceptions import FunctionTimedOut

from openfold3.core.data.io.sequence.template_alignment import (
    AlignmentErrorReason,
    AlignmentReadError,
    AlignmentReaderSettings,
    AlignmentSource,
    HitRow,
    QueryRow,
    open_alignment_reader,
    sniff_template_alignment_format,
)
from openfold3.core.data.io.structure.atom_array import write_atomarray_to_npz
from openfold3.core.data.io.structure.ccd_sqlite import CCDLike, SQLiteCCD, open_ccd
from openfold3.core.data.io.structure.template_metadata import (
    ChainRuleError,
    DictTemplateMetadataIndex,
    OverlayTemplateMetadataIndex,
    SQLiteTemplateMetadataIndex,
    TemplateChainMetadata,
    TemplateMetadataIndex,
    TemplateMetadataInfo,
    build_entry_metadata_from_arrays,
    build_entry_metadata_from_cif,
    chain_sequence_from_atom_array,
    check_template_metadata_index,
    select_single_residue_per_res_id,
    structure_available,
    write_template_metadata_sqlite,
)
from openfold3.core.data.pipelines.preprocessing.template import (
    TEMPLATE_ALIGNMENTS_DIRNAME,
    TEMPLATE_METADATA_FILENAME,
    TEMPLATE_STRUCTURE_ARRAYS_DIRNAME,
    TEMPLATE_STRUCTURES_DIRNAME,
    TemplatePreprocessorSettings,
)
from openfold3.core.data.pipelines.preprocessing.template_report import (
    DropReason,
    SkipReason,
    TemplateHitReport,
    count_hits,
    log_hit_report,
)
from openfold3.core.data.pipelines.sample_processing.template_candidates import (
    ChainTemplateInput,
    LRUMemo,
    TemplateChainCache,
    compute_release_date_cutoff,
    file_key,
)
from openfold3.core.data.primitives.sequence.hash import (
    get_file_content_hash,
    get_sequence_hash,
)
from openfold3.core.data.primitives.sequence.template_hit_filter import (
    QueryMismatchError,
    RejectReason,
    RepScanState,
    TemplateHitFilter,
    TemplateHitFilterSettings,
    new_rep_scan_state,
)
from openfold3.core.data.primitives.structure.template import (
    TemplateCandidate,
    load_template_cif_chains,
)
from openfold3.core.data.resources.ccd_one_letter import (
    UNKNOWN_LETTER,
    LazyOneLetterTable,
    OneLetterTable,
    letter_table_sha1,
)
from openfold3.core.data.tools.kalign import run_kalign

if TYPE_CHECKING:
    from openfold3.projects.of3_all_atom.config.dataset_config_components import (
        TemplateSettings,
    )
    from openfold3.projects.of3_all_atom.config.inference_query_format import (
        Chain,
        InferenceQuerySet,
        TemplateAlignmentOrigin,
    )

logger = logging.getLogger(__name__)

#: File name endings of the template alignments read at getitem
ALIGNMENT_SUFFIXES = (".sto", ".sto.zst", ".a3m", ".a3m.zst")
#: File name ending of hit tables converted at prepare_data
M8_SUFFIX = ".m8"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def user_set(tps: TemplatePreprocessorSettings, name: str) -> Any:
    """A settings path if the user set it, None if it is unset or derived from the
    output directory."""
    if name in tps._implicit_paths:
        return None
    return getattr(tps, name)


def resolver_can_add(tps: TemplatePreprocessorSettings) -> bool:
    """Whether the scan of an alignment at prepare_data can add any metadata record
    (structures can be downloaded, or read from a user structure directory)."""
    return (
        tps.fetch_missing_structures or user_set(tps, "structure_directory") is not None
    )


def effective_max_hits(template: TemplateSettings) -> int:
    """Templates to select per chain: ``n_templates`` with ``take_top_k``, else
    ``max_hits``."""
    return template.n_templates if template.take_top_k else template.max_hits


def m8_override_key(path: Path, query_sequence: str) -> str:
    """Key of an alignment or hit table in ``run_alignment_paths``."""
    return f"{Path(path).resolve()}|seq-{get_sequence_hash(query_sequence.upper())}"


def inference_letter_table(
    global_index: TemplateMetadataIndex | None, ccd: CCDLike
) -> OneLetterTable:
    """The global index's one-letter table if one is configured (records built at
    inference then use it too), else the CCD's."""
    if global_index is not None:
        return global_index.letters
    if isinstance(ccd, SQLiteCCD):
        return ccd.letters
    return LazyOneLetterTable(ccd)


def run_local_info(letters: OneLetterTable) -> TemplateMetadataInfo:
    """The meta row of a run-local metadata index."""
    lazy = isinstance(letters, LazyOneLetterTable)
    return TemplateMetadataInfo(
        snapshot_date=None,
        letter_table_sha1=None if lazy else letter_table_sha1(letters),
    )


def _add_first(index: DictTemplateMetadataIndex, record: TemplateChainMetadata) -> None:
    """Adds a record unless the index has its chain: the first record is kept."""
    if (
        index.get_by_label_chain(record.pdb_id, record.label_chain_id) is None
        and index.get_by_author_chain(record.pdb_id, record.auth_chain_id) is None
    ):
        index.add(record)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class InferenceTemplateJob:
    """The preparation of one template alignment or hit table for one query sequence.

    ``key`` is ``seq-<sequence hash>.aln-<file content hash>``; ``paths`` are the
    resolved paths by which the chains sharing the job name the file and ``chains``
    their chain IDs by query name. ``origin`` is where ``path`` comes from.
    """

    key: str
    kind: str
    path: Path
    query_sequence: str
    paths: list[Path]
    chains: dict[str, list[str]]
    origin: TemplateAlignmentOrigin


@dataclasses.dataclass(slots=True)
class PrepareJobResult:
    """The outcome of one preparation job (picklable); ``report`` is None if there
    is nothing to report."""

    key: str
    status: str
    normalised_path: Path | None
    records: list[TemplateChainMetadata]
    #: See ``M8HitRowReader.label_named_hit``
    label_named_hit: tuple[str, str] | None = None
    report: TemplateHitReport | None = None


def _template_chains(
    query_set: InferenceQuerySet, tps: TemplatePreprocessorSettings
) -> Iterator[tuple[str, Chain]]:
    """The chains of the query set with template inputs and a template molecule
    type, each with its query's name."""
    for query_name, query in query_set.queries.items():
        for chain in query.chains:
            if chain.template_alignment_file_path is None and not (
                chain.template_cif_paths
            ):
                continue
            if chain.molecule_type not in tps.moltypes:
                logger.warning(
                    "Chain %s of query %s has template inputs, but templates are not "
                    "used for its molecule type %s; they are ignored",
                    chain.chain_ids,
                    query_name,
                    chain.molecule_type.name,
                )
                continue
            yield query_name, chain


def validate_cif_direct_explicit(
    chain: Chain, ccd: CCDLike, letters: OneLetterTable
) -> None:
    """Checks the template structures named for a chain.

    Raises:
        ValueError:
            If a file cannot be read or cleaned, a named chain is missing from its
            file (or is not a protein chain), or no residue of it aligns to the query.
    """
    query_sequence = (chain.sequence or "").upper()
    # Called with chain IDs set; the query format then requires paths and no None ID
    paths = cast("list[Path]", chain.template_cif_paths)
    labels = cast("list[str]", chain.template_cif_chain_ids)
    for path, label in zip(paths, labels, strict=True):
        try:
            chains = load_template_cif_chains(Path(path), [label], ccd, None)
            aligned = (
                _align_cif_chain(query_sequence, chains[label], letters)
                if label in chains
                else None
            )
        except Exception as e:
            raise ValueError(
                f"Chain {chain.chain_ids}: template structure {path} cannot be used: "
                f"{type(e).__name__}: {e}"
            ) from e
        if label not in chains:
            raise ValueError(
                f"Chain {chain.chain_ids}: template structure {path} has no protein "
                f"chain {label!r} (template_cif_chain_ids are label chain IDs)."
            )
        if aligned is None:
            raise ValueError(
                f"Chain {chain.chain_ids}: no residue of chain {label!r} of template "
                f"structure {path} aligns to the query sequence."
            )


def collect_inference_template_jobs(
    query_set: InferenceQuerySet,
    tps: TemplatePreprocessorSettings,
    ccd: CCDLike,
    letters: OneLetterTable,
) -> list[InferenceTemplateJob]:
    """Checks the template inputs of a query set and returns its preparation jobs, in
    query and chain order: one per distinct (file content, query sequence).

    Raises:
        ValueError:
            For a template alignment of an unsupported format (including a
            preprocessed template cache ``.npz``), an ``.m8`` with the hits of more
            than one query, an alignment that is not hmmsearch/hmmalign output
            against pdb_seqres, or directly given template structures that cannot be
            used.
    """
    jobs: dict[str, InferenceTemplateJob] = {}
    for query_name, chain in _template_chains(query_set, tps):
        if chain.template_alignment_file_path is None:
            if chain.template_cif_chain_ids is not None:
                validate_cif_direct_explicit(chain, ccd, letters)
            continue
        path = Path(chain.template_alignment_file_path)
        if path.name.endswith(".npz"):
            raise ValueError(
                f"Chain {chain.chain_ids}: {path} is a preprocessed template cache, "
                "which is no longer supported; point template_alignment_file_path at "
                "the raw .sto/.a3m/.m8 alignment the cache was built from (e.g. the "
                "path in the original query or query_msa.json) and re-run."
            )
        if not path.name.endswith((*ALIGNMENT_SUFFIXES, M8_SUFFIX)):
            raise ValueError(
                f"Chain {chain.chain_ids}: unsupported template alignment format "
                f"{path.name}; use one of "
                f"{', '.join((*ALIGNMENT_SUFFIXES, M8_SUFFIX))}."
            )
        if path.name.endswith(M8_SUFFIX):
            n_queries = (
                pd.read_csv(path, sep="\t", header=None, usecols=[0])[0].nunique()
                if path.read_text().strip()
                else 0
            )
            if n_queries > 1:
                raise ValueError(
                    f"Chain {chain.chain_ids}: {path} holds the hits of {n_queries} "
                    "queries (e.g. ColabFold's combined pdb70.m8); pass one chain's "
                    "hits."
                )
        else:
            sniff_template_alignment_format(
                AlignmentSource.from_file(path),
                settings=AlignmentReaderSettings(),
            )
        path = path.resolve()
        query_sequence = (chain.sequence or "").upper()
        key = (
            f"seq-{get_sequence_hash(query_sequence)}.aln-{get_file_content_hash(path)}"
        )
        if key not in jobs:
            kind = "m8" if path.name.endswith(M8_SUFFIX) else "alignment"
            jobs[key] = InferenceTemplateJob(
                key,
                kind,
                path,
                query_sequence,
                paths=[],
                chains={},
                origin=chain._template_alignment_origin,
            )
        jobs[key].paths.append(path)
        jobs[key].chains.setdefault(query_name, []).extend(chain.chain_ids)
    return list(jobs.values())


# ---------------------------------------------------------------------------
# Metadata views
# ---------------------------------------------------------------------------


class ArraysOnlyMetadataView:
    """The global metadata index as seen at inference.

    A global record's ``has_mmcif`` refers to the mirror the index was built from,
    which the run need not have, so its structure counts as available only through
    the global structure arrays (``has_array=False`` without them).
    """

    def __init__(
        self, index: TemplateMetadataIndex, *, arrays_configured: bool
    ) -> None:
        self._index = index
        self.arrays_configured = arrays_configured

    def _view(
        self, record: TemplateChainMetadata | None
    ) -> TemplateChainMetadata | None:
        if record is None:
            return None
        has_array = record.has_array and self.arrays_configured
        if not record.has_mmcif and has_array == record.has_array:
            return record
        return dataclasses.replace(record, has_mmcif=False, has_array=has_array)

    @property
    def info(self) -> TemplateMetadataInfo:
        return self._index.info

    @property
    def letters(self) -> OneLetterTable:
        return self._index.letters

    def get_by_author_chain(
        self, pdb_id: str, auth_chain_id: str
    ) -> TemplateChainMetadata | None:
        return self._view(self._index.get_by_author_chain(pdb_id, auth_chain_id))

    def get_by_label_chain(
        self, pdb_id: str, label_chain_id: str
    ) -> TemplateChainMetadata | None:
        return self._view(self._index.get_by_label_chain(pdb_id, label_chain_id))

    def close(self) -> None:
        self._index.close()


def _available(record: TemplateChainMetadata) -> bool:
    return structure_available(record, None)


# ---------------------------------------------------------------------------
# Structure resolution
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class _JobCtx:
    """State of one preparation job.

    The job runs in the thread of ``func_timeout``, which can keep running after a
    timeout. The job thread adds records to ``write`` and publishes files only under
    ``lock`` and while ``stopped`` is unset; the caller sets ``stopped`` and takes its
    snapshot of the records under ``lock``, so nothing changes after the snapshot.
    """

    write: DictTemplateMetadataIndex
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    stopped: bool = False
    meta: PrepareMetadataIndex | None = None
    reader: Any = None
    state: RepScanState | None = None


def _write_file(dest: Path, write: Callable[[BinaryIO], object], ctx: _JobCtx) -> bool:
    """Writes ``dest`` through a temporary file and ``os.replace``; False if the job
    was stopped (nothing is published)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp-{os.getpid()}-{uuid4().hex}"
    try:
        with open(tmp, "wb") as f:
            write(f)
        with ctx.lock:
            if ctx.stopped:
                return False
            os.replace(tmp, dest)
        return True
    finally:
        tmp.unlink(missing_ok=True)


class TemplateStructureResolver:
    """Finds the structure of a template entry at prepare_data and builds its records.

    The mmCIF file is read from the user structure directory or the run's downloads,
    else downloaded from RCSB. Each protein chain's record is built from its
    structure array (user arrays, then run arrays), else a run array is written if
    run arrays are active. User directories are never written. Results are memoized
    per entry, except network failures.
    """

    def __init__(
        self,
        tps: TemplatePreprocessorSettings,
        ccd: CCDLike,
        letters: OneLetterTable,
    ) -> None:
        # Set by prepare_inference_template_inputs before any job runs
        assert tps.run_structure_directory is not None
        self.run_structure_directory = Path(tps.run_structure_directory)
        self.cif_directories = [
            Path(d)
            for d in (user_set(tps, "structure_directory"), tps.run_structure_directory)
            if d is not None
        ]
        self.run_array_directory = tps.run_structure_array_directory
        self.array_directories = [
            Path(d)
            for d in (tps.structure_array_directory, tps.run_structure_array_directory)
            if d is not None
        ]
        self.fetch_missing_structures = tps.fetch_missing_structures
        self.ccd = ccd
        self.letters = letters
        self._memo: dict[str, list[TemplateChainMetadata] | None] = {}
        self.n_resolves = 0

    def ensure_entry(
        self, pdb_id: str, ctx: _JobCtx
    ) -> list[TemplateChainMetadata] | None:
        """The records of every protein chain of an entry, or None if its structure
        is unavailable."""
        pdb_id = pdb_id.lower()
        if pdb_id in self._memo:
            return self._memo[pdb_id]
        records, memoize = self._resolve(pdb_id, ctx)
        if memoize:
            self._memo[pdb_id] = records
        return records

    def _resolve(
        self, pdb_id: str, ctx: _JobCtx
    ) -> tuple[list[TemplateChainMetadata] | None, bool]:
        name = f"{pdb_id}.cif"
        cif_path = next(
            (d / name for d in self.cif_directories if (d / name).is_file()), None
        )
        if cif_path is None and not self.fetch_missing_structures:
            return None, True
        # The budget counts structures parsed or downloaded, not lookups
        self.n_resolves += 1
        if cif_path is None:
            status = self._fetch_cif(pdb_id, self.run_structure_directory / name, ctx)
            if status != "ok":
                # A network failure may pass; it is not memoized
                return None, status == "invalid"
            cif_path = self.run_structure_directory / name

        try:
            # An entry the builder cannot parse or clean has no records
            cif_records, chains = build_entry_metadata_from_cif(
                cif_path, self.ccd, self.letters
            )
            records = [
                self._record_with_array(pdb_id, label, record, chains, ctx)
                for label, record in cif_records.items()
            ]
        except Exception as e:
            logger.debug(f"Template structure {cif_path} cannot be used: {e}")
            return None, True
        return records, True

    def _record_with_array(
        self,
        pdb_id: str,
        label: str,
        record: TemplateChainMetadata,
        chains: Mapping[str, AtomArray[Any]],
        ctx: _JobCtx,
    ) -> TemplateChainMetadata:
        """The record of a chain, built from the structure array getitem loads."""
        array_name = Path(pdb_id) / f"{pdb_id}_{label}.npz"
        for directory in self.array_directories:
            if (directory / array_name).is_file():
                record = build_entry_metadata_from_arrays(
                    directory / array_name, record.release_date, self.letters
                )
                return dataclasses.replace(record, has_array=True, has_mmcif=True)
        chain = chains[label]
        has_array = self.run_array_directory is not None and _write_file(
            Path(self.run_array_directory) / array_name,
            # np.savez also takes a file object
            lambda f: write_atomarray_to_npz(chain, f),  # type: ignore[arg-type]
            ctx,
        )
        return dataclasses.replace(record, has_array=has_array, has_mmcif=True)

    def _fetch_cif(
        self, pdb_id: str, dest: Path, ctx: _JobCtx
    ) -> Literal["ok", "invalid", "network"]:
        """Downloads an entry's mmCIF file from RCSB to ``dest``."""
        try:
            # A text format: biotite returns a StringIO
            content = cast(io.StringIO, rcsb.fetch(pdb_id, "cif")).getvalue().encode()
        except RequestError as e:
            # biotite also raises it, from the HTTPError, for an HTTP error status
            # other than 404 (a rate limit, a server error); only the rest is an
            # invalid ID
            if not isinstance(e.__context__, requests.HTTPError):
                return "invalid"
            logger.warning(
                f"Template structure {pdb_id} cannot be downloaded: {e.__context__}"
            )
            return "network"
        except Exception as e:
            logger.warning(f"Template structure {pdb_id} cannot be downloaded: {e}")
            return "network"
        if not _write_file(dest, lambda f: f.write(content), ctx):
            return "network"
        return "ok"


class PrepareMetadataIndex:
    """The metadata index the scans at prepare_data read.

    Serves the global record if its structure is available, else a run-local one,
    and resolves missing structures (``TemplateStructureResolver``), parsing or
    downloading at most ``budget`` per job. A hit absent from the global index is
    rejected without a download when the cutoff is on or before the index's snapshot
    date (it was released after the snapshot, or the index builder dropped it).
    ``n_unavailable_after_cutoff`` counts the author chain lookups that found a record
    without a structure that also fails the date check, ``budget_spent`` is whether a
    structure was not looked up because of ``budget``. Never pickled.
    """

    def __init__(
        self,
        global_: ArraysOnlyMetadataView | None,
        resolver: TemplateStructureResolver | None,
        budget: int,
        cutoff: date | None,
        ctx: _JobCtx,
    ) -> None:
        self.global_ = global_
        self.write = ctx.write
        self.resolver = resolver
        self.budget = budget
        self.cutoff = cutoff
        self.ctx = ctx
        snapshot = global_.info.snapshot_date if global_ is not None else None
        self.skip_absent = (
            snapshot is not None and cutoff is not None and cutoff <= snapshot
        )
        self.read = OverlayTemplateMetadataIndex(
            *[index for index in (global_, ctx.write) if index is not None],
            prefer=_available,
        )
        self.n_unavailable_after_cutoff = 0
        self.budget_spent = False

    @property
    def info(self) -> TemplateMetadataInfo:
        return self.read.info

    @property
    def letters(self) -> OneLetterTable:
        return self.read.letters

    def _resolve_entry(self, pdb_id: str) -> None:
        assert self.resolver is not None  # _get resolves only with a resolver
        resolved_records = self.resolver.ensure_entry(pdb_id, self.ctx) or ()
        # The entry's records are added together, and none once the job is stopped
        with self.ctx.lock:
            if self.ctx.stopped:
                return
            for resolved in resolved_records:
                in_global = (
                    self.global_.get_by_label_chain(
                        resolved.pdb_id, resolved.label_chain_id
                    )
                    if self.global_ is not None
                    else None
                )
                if in_global is None or not _available(in_global):
                    _add_first(self.write, resolved)

    def get_by_author_chain(
        self, pdb_id: str, auth_chain_id: str
    ) -> TemplateChainMetadata | None:
        record = self._get(
            pdb_id, lambda index: index.get_by_author_chain(pdb_id, auth_chain_id)
        )
        if record is not None and not _available(record) and self.after_cutoff(record):
            self.n_unavailable_after_cutoff += 1
        return record

    def get_by_label_chain(
        self, pdb_id: str, label_chain_id: str
    ) -> TemplateChainMetadata | None:
        return self._get(
            pdb_id, lambda index: index.get_by_label_chain(pdb_id, label_chain_id)
        )

    def after_cutoff(self, record: TemplateChainMetadata) -> bool:
        return self.cutoff is not None and record.release_date > self.cutoff

    def _get(
        self,
        pdb_id: str,
        get: Callable[[TemplateMetadataIndex], TemplateChainMetadata | None],
    ) -> TemplateChainMetadata | None:
        record = get(self.read)
        if record is None:
            if self.skip_absent:
                return None
        elif _available(record) or self.after_cutoff(record):
            # A record that fails the date check is not resolved
            return record
        if self.resolver is None:
            return record
        if self.resolver.n_resolves >= self.budget:
            self.budget_spent = True
            return record
        self._resolve_entry(pdb_id)
        return get(self.read)

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Hit tables (m8)
# ---------------------------------------------------------------------------


def _trim_unpaired_inserts(columns: list[str]) -> str:
    """Drops template-only residues (lowercase) before the first and after the last
    paired column."""
    out = []
    seen_pair = 0
    n_pairs_total = sum(1 for c in columns if c.isupper())
    for c in columns:
        if c.islower():
            if 0 < seen_pair < n_pairs_total:
                out.append(c)
            continue
        if c.isupper():
            seen_pair += 1
        out.append(c)
    return "".join(out)


def kalign_hit_row(
    query: str, rec: TemplateChainMetadata
) -> tuple[str, str, bytes] | None:
    """An alignment row ``(name, description, aligned)`` of a template chain against
    the uppercase query, built with Kalign; None if Kalign changed a sequence or
    paired no residue.

    The row has one match column per query residue and lowercase inserts between
    paired residues, and is named like hmmsearch rows against pdb_seqres, so the hit
    filter reads back exactly the pairs Kalign made.
    """
    if not query or not rec.sequence:
        return None
    query_aligned, template_aligned = run_kalign([query, rec.sequence])[:2]
    if (
        query_aligned.replace("-", "").upper() != query
        or template_aligned.replace("-", "").upper() != rec.sequence.upper()
    ):
        return None
    columns: list[str] = []
    t = 0
    first = last = None
    for q_char, t_char in zip(query_aligned, template_aligned, strict=True):
        if q_char != "-" and t_char != "-":
            columns.append(t_char.upper())
            first = t if first is None else first
            last = t
            t += 1
        elif q_char != "-":
            columns.append("-")
        elif t_char != "-":
            columns.append(t_char.lower())
            t += 1
    if first is None or last is None:
        return None
    aligned = _trim_unpaired_inserts(columns)
    name = f"{rec.pdb_id}_{rec.auth_chain_id}/{first + 1}-{last + 1}"
    description = f"mol:protein length:{len(rec.sequence)}"
    return name, description, aligned.encode("ascii")


def write_alignment_a3m(
    path: Path, query_sequence: str, rows: Sequence[tuple[str, str, bytes]]
) -> None:
    """Writes a query row and hit rows as an A3M file (atomically replaced)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [">query", query_sequence]
    for name, description, aligned in rows:
        lines.append(f">{name} {description}".rstrip())
        lines.append(aligned.decode("ascii"))
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}-{uuid4().hex}"
    try:
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


#: How far the identity recomputed for a hit may be from the one its row states, for
#: residues that differ between the search database and the entry (e.g. modified ones)
_IDENTITY_TOLERANCE = 0.05
#: A table is not read further once this many more of its hits fit a label chain ID
#: than an author chain ID
_LABEL_NAMED_LEAD = 3


@dataclasses.dataclass(frozen=True, slots=True)
class M8Hit:
    """One row of a hit table. ``identity`` is a fraction, starts are 1-based and
    ``cigar`` is None for a gapped hit of a table without a CIGAR column."""

    template_id: str
    identity: float
    query_start: int
    template_start: int
    cigar: str | None

    def split_id(self) -> tuple[str, str] | None:
        """The PDB ID and chain ID, or None if the name does not hold both."""
        pdb_id, sep, chain_id = self.template_id.rpartition("_")
        return (pdb_id.lower(), chain_id) if sep else None

    def fits(self, query: str, template: str) -> bool | None:
        """Whether the hit's alignment, applied to a template sequence, has the
        identity the row states; None if the row does not hold its alignment."""
        if self.cigar is None:
            return None
        q, t = self.query_start - 1, self.template_start - 1
        n_columns = n_identical = 0
        for length, op in re.findall(r"(\d+)([MID])", self.cigar):
            n = int(length)
            n_columns += n
            if op == "M":
                n_identical += sum(
                    a == b for a, b in zip(query[q : q + n], template[t : t + n])
                )
            # I: query residues only, D: template residues only
            q += n if op != "D" else 0
            t += n if op != "I" else 0
        if n_columns == 0:
            return None
        if t > len(template):
            return False
        return abs(n_identical / n_columns - self.identity) <= _IDENTITY_TOLERANCE


def _parse_m8_hits(rows: pd.DataFrame) -> list[M8Hit]:
    """The hits of a table of 12 or 13 columns, in row order."""
    # BLAST states the identity in percent, MMseqs2 and ColabFold as a fraction
    scale = 100 if (rows[2] > 1).any() else 1
    hits = []
    for row in rows.itertuples(index=False, name=None):
        cigar = str(row[12]) if len(row) == 13 else None
        if cigar is None and row[5] == 0:
            # Without gap openings, the alignment is one stretch of pairs
            cigar = f"{row[3]}M"
        hits.append(
            M8Hit(
                template_id=str(row[1]),
                identity=row[2] / scale,
                query_start=row[6],
                template_start=row[8],
                cigar=cigar,
            )
        )
    return hits


class M8HitRowReader:
    """Reads an m8 hit table as alignment rows, one per read, for the scan at
    prepare_data.

    Each hit (``<pdb>_<author chain>``, as ColabFold names them) is looked up in the
    metadata index by author chain ID, resolving its structure if needed, and
    aligned to the query with Kalign; hits that cannot be built are skipped and
    counted by reason in ``dropped``. The index's record names the label chain whose
    structure is used. ``built_rows`` keeps the built rows in table (stable e-value)
    order.

    Earlier versions of OpenFold3 saved ColabFold's hits by label chain ID. Each hit
    read is therefore also compared with the chain its ID names as a label chain ID,
    among the records in ``loaded`` (no structure is resolved for it);
    ``label_named_hit`` tells whether the table is such an old one.
    """

    def __init__(
        self,
        path: Path,
        query_sequence: str,
        metadata: TemplateMetadataIndex | PrepareMetadataIndex,
        loaded: TemplateMetadataIndex,
    ) -> None:
        path = Path(path)
        self.query_sequence = query_sequence.upper()
        self.metadata = metadata
        self.loaded = loaded
        self.source = AlignmentSource.from_file(path)
        self.query = QueryRow(
            name="query",
            sequence=self.query_sequence,
            n_match_columns=len(self.query_sequence),
        )
        self.n_match_columns = len(self.query_sequence)
        self.built_rows: list[tuple[str, str, bytes]] = []
        self.dropped: Counter[DropReason] = Counter()
        self.rows_consumed = 0
        self.exhausted = False
        self.truncated_at: int | None = None
        self._n_author_named = 0
        self._label_named: list[tuple[str, str]] = []
        self._hits: list[M8Hit] = []
        # An empty file has no rows
        if path.read_text().strip():
            rows = pd.read_csv(path, sep="\t", header=None)
            if len(rows.columns) not in (12, 13):
                raise AlignmentReadError(
                    AlignmentErrorReason.BAD_HEADER,
                    f"{path}: m8 rows have {len(rows.columns)} columns, not 12 or 13",
                )
            # Stable, so hits with equal e-values keep their order in the file
            rows = rows.sort_values(10, kind="stable", ignore_index=True)
            self._hits = _parse_m8_hits(rows)
        self.n_hits = len(self._hits)
        self._next = 0

    def _count_chain_id_kind(
        self,
        hit: M8Hit,
        pdb_id: str,
        chain_id: str,
        author: TemplateChainMetadata | None,
    ) -> None:
        """Counts a hit whose chain ID fits only as an author or only as a label
        chain ID. A hit that fits as both, or as neither, tells nothing."""
        label = self.loaded.get_by_label_chain(pdb_id, chain_id)
        if (
            author is not None
            and label is not None
            and author.label_chain_id == label.label_chain_id
        ):
            return

        def fits(record: TemplateChainMetadata | None) -> bool:
            if record is None:
                return False
            # Without the alignment, a chain of that name is all there is to check
            return hit.fits(self.query_sequence, record.sequence.upper()) is not False

        fits_author, fits_label = fits(author), fits(label)
        if fits_author and not fits_label:
            self._n_author_named += 1
        elif fits_label and not fits_author:
            assert label is not None  # it fits
            self._label_named.append((hit.template_id, label.auth_chain_id))

    def label_named_hit(self) -> tuple[str, str] | None:
        """A hit named by label chain ID and the author chain ID it should have, if
        more of the hits read so far fit only as label than only as author chain
        IDs; else None."""
        if len(self._label_named) > self._n_author_named:
            return self._label_named[0]
        return None

    def _build_row(self, hit: M8Hit) -> tuple[str, str, bytes] | DropReason:
        """The alignment row of a hit, or why it is dropped."""
        ids = hit.split_id()
        if ids is None:
            return RejectReason.BAD_DESCRIPTION
        record = self.metadata.get_by_author_chain(*ids)
        self._count_chain_id_kind(hit, *ids, record)
        if record is None:
            return RejectReason.NO_METADATA
        if not _available(record):
            too_recent = isinstance(
                self.metadata, PrepareMetadataIndex
            ) and self.metadata.after_cutoff(record)
            return SkipReason.AFTER_CUTOFF if too_recent else RejectReason.NO_STRUCTURE
        row = kalign_hit_row(self.query_sequence, record)
        return RejectReason.MAPPING_ERROR if row is None else row

    def read(self, n: int) -> list[HitRow]:
        while (
            self._next < len(self._hits)
            and len(self._label_named) - self._n_author_named < _LABEL_NAMED_LEAD
        ):
            hit = self._hits[self._next]
            self._next += 1
            built = self._build_row(hit)
            if isinstance(built, DropReason):
                self.dropped[built] += 1
            else:
                self.built_rows.append(built)
                self.rows_consumed = len(self.built_rows)
                name, description, aligned = built
                return [HitRow(self.rows_consumed, name, description, aligned)]
        self.exhausted = True
        return []

    def close(self) -> None:
        pass


class _NoAlignmentRows(Exception):
    """An empty template alignment or hit table."""


# ---------------------------------------------------------------------------
# Preparation jobs
# ---------------------------------------------------------------------------


def _scan_job(
    job: InferenceTemplateJob,
    template: TemplateSettings,
    cutoff: date | None,
    max_hits: int,
    ctx: _JobCtx,
) -> None:
    """The timed part of a job; closes its reader in its own thread."""
    assert ctx.meta is not None  # set by _run_job
    try:
        if job.kind == "alignment":
            source = AlignmentSource.from_file(job.path)
            ctx.reader = open_alignment_reader(
                source, settings=AlignmentReaderSettings()
            )
            if ctx.reader.empty_file:
                raise _NoAlignmentRows
        else:
            ctx.reader = M8HitRowReader(
                job.path, job.query_sequence, ctx.meta, ctx.meta.read
            )
            if ctx.reader.n_hits == 0:
                raise _NoAlignmentRows
        state = new_rep_scan_state(ctx.reader, job.query_sequence)
        ctx.state = state
        hit_filter = TemplateHitFilter(
            TemplateHitFilterSettings(**template.filter.model_dump()),
            structure_mode=None,
        )
        hit_filter.select(state, cutoff, max_hits, ctx.meta, lambda _: ctx.reader)
    finally:
        if ctx.reader is not None:
            ctx.reader.close()


def _hit_report(ctx: _JobCtx, *, timeout: int | None) -> TemplateHitReport | None:
    """What became of the hits of a job's alignment, scanned to the end or until
    ``timeout`` seconds were over; None if no hit was examined."""
    n_selected, dropped, n_hits, n_realigned = 0, Counter[DropReason](), None, 0
    assert ctx.meta is not None  # set by _run_job
    # A job can time out before the scan starts
    if ctx.state is not None:
        n_selected, dropped = count_hits(ctx.state, ctx.meta.cutoff)
        n_realigned = ctx.state.n_realigned
        if isinstance(ctx.reader, M8HitRowReader):
            dropped += ctx.reader.dropped
            n_hits = ctx.reader.n_hits
        else:
            n_hits = len(ctx.state.evals) if ctx.state.exhausted else None
            # The filter checks the structure before the date: the date is the reason
            # that providing the structure would not change
            n_recent = ctx.meta.n_unavailable_after_cutoff
            dropped += Counter({SkipReason.AFTER_CUTOFF: n_recent})
            dropped -= Counter({RejectReason.NO_STRUCTURE: n_recent})
    problem = None
    if ctx.state is not None and ctx.state.truncated_at is not None:
        problem = (
            f"the file is broken from hit row {ctx.state.truncated_at} on; the rows "
            "before it are used"
        )
    if timeout is not None:
        problem = (
            f"stopped after {timeout} s, keeping what was found before; raise "
            "template_preprocessor_settings.preprocess_timeout to search further"
        )
    report = TemplateHitReport(
        n_selected=n_selected,
        dropped=dict(dropped),
        n_hits=n_hits,
        n_realigned=n_realigned,
        resolve_limit=ctx.meta.budget if ctx.meta.budget_spent else None,
        problem=problem,
        timed_out=timeout is not None,
    )
    # Without a hit examined (no templates wanted) there is nothing to report
    return report if report.n_examined or n_hits == 0 or report.timed_out else None


def _failed_report(problem: str, trace: str | None = None) -> TemplateHitReport:
    return TemplateHitReport(
        n_selected=0,
        dropped={},
        n_hits=None,
        problem=problem,
        failed=True,
        traceback=trace,
    )


def _run_job(
    job: InferenceTemplateJob,
    *,
    template: TemplateSettings,
    tps: TemplatePreprocessorSettings,
    cutoff: date | None,
    max_hits: int,
) -> PrepareJobResult:
    """Runs one preparation job (in a worker process, or in-process).

    The job runs in a thread that a timeout does not stop; after a timeout only what
    it finished before is used: the records of fully resolved entries and, for a hit
    table, the rows converted so far.
    """
    ccd = open_ccd(tps.ccd_file_path)
    global_ = (
        ArraysOnlyMetadataView(
            SQLiteTemplateMetadataIndex(tps.metadata_path),
            arrays_configured=tps.structure_array_directory is not None,
        )
        if tps.metadata_path is not None
        else None
    )
    try:
        letters = inference_letter_table(global_, ccd)
        ctx = _JobCtx(
            write=DictTemplateMetadataIndex(
                info=run_local_info(letters), letters=letters
            )
        )
        resolver = (
            TemplateStructureResolver(tps, ccd, letters)
            if resolver_can_add(tps)
            else None
        )
        ctx.meta = PrepareMetadataIndex(
            global_, resolver, tps.max_prepare_resolves, cutoff, ctx
        )
        report = None
        try:
            func_timeout(
                tps.preprocess_timeout,
                _scan_job,
                args=(job, template, cutoff, max_hits, ctx),
            )
            status = "ok"
        except FunctionTimedOut:
            status = "timeout_partial"
        except _NoAlignmentRows:
            status = "no_alignment_rows"
            report = TemplateHitReport(n_selected=0, dropped={}, n_hits=0)
        except QueryMismatchError as e:
            status = "query_mismatch"
            detail = str(e).removeprefix(f"{job.path}: ")
            report = _failed_report(
                f"not computed for this query sequence ({detail}); rerun the template "
                "search for the sequence"
            )
        except AlignmentReadError as e:
            status = "alignment_error"
            report = _failed_report(f"the file cannot be read: {e}")
        except Exception as e:
            status = "error"
            report = _failed_report(
                f"unexpected error: {type(e).__name__}: {e}", traceback.format_exc()
            )

        # After a timeout the job's thread may still run: nothing it does from here
        # on is kept
        with ctx.lock:
            ctx.stopped = True
            records = list(ctx.write.records())
            is_m8 = isinstance(ctx.reader, M8HitRowReader)
            rows = list(ctx.reader.built_rows) if is_m8 else []
            label_named_hit = ctx.reader.label_named_hit() if is_m8 else None
            if status in ("ok", "timeout_partial"):
                timed_out = status == "timeout_partial"
                report = _hit_report(
                    ctx, timeout=tps.preprocess_timeout if timed_out else None
                )
    finally:
        if global_ is not None:
            global_.close()
        if isinstance(ccd, SQLiteCCD):
            ccd.close()

    normalised = None
    if job.kind == "m8" and status not in (
        "error",
        "alignment_error",
        "no_alignment_rows",
    ):
        assert tps.output_directory is not None  # checked by ensure_output_directories
        normalised = (
            Path(tps.output_directory) / TEMPLATE_ALIGNMENTS_DIRNAME / f"{job.key}.a3m"
        )
        write_alignment_a3m(normalised, job.query_sequence, rows)

    return PrepareJobResult(
        key=job.key,
        status=status,
        normalised_path=normalised,
        records=records,
        label_named_hit=label_named_hit,
        report=report,
    )


def _check_author_named(
    jobs: list[InferenceTemplateJob], results: list[PrepareJobResult]
) -> None:
    """Raises if a hit table names its hits by label chain ID, as the
    ``colabfold_template.m8`` files of earlier versions do.

    Raises:
        ValueError: naming every such hit table.
    """
    old_tables = [
        f"  {path} (e.g. {result.label_named_hit[0]} is author chain "
        f"{result.label_named_hit[1]})"
        for job, result in zip(jobs, results, strict=True)
        if result.label_named_hit is not None
        for path in dict.fromkeys(job.paths)
    ]
    if old_tables:
        raise ValueError(
            "These .m8 template hit tables name label chain IDs, but .m8 files are "
            "read by author chain ID:\n" + "\n".join(old_tables) + "\n"
            "Earlier versions of OpenFold3 saved colabfold_template.m8 files this way. "
            "Query the ColabFold server again to replace them, or remove "
            "template_alignment_file_path from the chains to run without them."
        )


def prepare_inference_template_inputs(
    query_set: InferenceQuerySet,
    template: TemplateSettings,
    tps: TemplatePreprocessorSettings,
) -> None:
    """Checks and prepares the template inputs of an inference query set, once,
    before the datasets are built.

    Sets the run fields of ``tps`` (``run_metadata_path`` if any record was built,
    ``run_structure_directory``, ``run_structure_array_directory`` and
    ``run_alignment_paths``), all under the output directory; a run index of an
    earlier run there is replaced.

    Raises:
        ValueError:
            For template inputs that cannot be used, hit tables that name label
            chain IDs, or a global metadata index of another version or one-letter
            table (``TemplateMetadataVersionError``).
    """
    ccd = open_ccd(tps.ccd_file_path)
    global_index = None
    try:
        if tps.metadata_path is not None:
            check_template_metadata_index(
                tps.metadata_path,
                mode=None,
                template_file_format="npz",
                ccd=ccd,
            )
            global_index = SQLiteTemplateMetadataIndex(tps.metadata_path)
        letters = inference_letter_table(global_index, ccd)
        jobs = collect_inference_template_jobs(query_set, tps, ccd, letters)

        tps.run_metadata_path = None
        tps.run_structure_array_directory = None
        tps.run_structure_directory = None
        tps.run_alignment_paths = {}
        if not jobs:
            return

        tps.ensure_output_directories()
        assert tps.output_directory is not None  # checked by ensure_output_directories
        out = Path(tps.output_directory)
        tps.run_structure_directory = out / TEMPLATE_STRUCTURES_DIRNAME
        if tps.preparse_structures or tps.structure_array_directory is not None:
            tps.run_structure_array_directory = out / TEMPLATE_STRUCTURE_ARRAYS_DIRNAME
        cutoff = compute_release_date_cutoff(
            None, template.max_release_date, template.min_release_date_diff_days
        )
        max_hits = effective_max_hits(template)

        worker = functools.partial(
            _run_job, template=template, tps=tps, cutoff=cutoff, max_hits=max_hits
        )
        if tps.n_processes == 1 or len(jobs) <= 1:
            results = [worker(job) for job in jobs]
        else:
            executor = ProcessPoolExecutor(
                tps.n_processes, mp_context=mp.get_context("forkserver")
            )
            try:
                results = list(executor.map(worker, jobs, chunksize=tps.chunksize))
            finally:
                executor.shutdown(wait=True, cancel_futures=True)

        _check_author_named(jobs, results)

        # Merge in job order, so the run-local index does not depend on scheduling
        records = DictTemplateMetadataIndex(
            info=run_local_info(letters), letters=letters
        )
        for result in results:
            for record in result.records:
                _add_first(records, record)
        if len(records) > 0:
            path = out / TEMPLATE_METADATA_FILENAME
            write_template_metadata_sqlite(
                records.records(),
                path,
                info=run_local_info(letters),
                letters=dict(letters),
                overwrite=True,
            )
            tps.run_metadata_path = path

        for job, result in zip(jobs, results, strict=True):
            # Logged here: the log level is not set in worker processes
            if result.report is not None:
                log_hit_report(
                    logger,
                    result.report,
                    chains=job.chains,
                    path=job.path,
                    origin=job.origin,
                    is_m8=job.kind == "m8",
                    cutoff=cutoff,
                )
            # An alignment known to be unusable is not tried again at getitem
            if job.kind != "m8" and result.status not in (
                "query_mismatch",
                "alignment_error",
            ):
                continue
            normalised = result.normalised_path
            # Chains of the job may name copies of the file at other paths
            for path in dict.fromkeys(job.paths):
                tps.run_alignment_paths[m8_override_key(path, job.query_sequence)] = (
                    None if normalised is None else str(normalised)
                )
    finally:
        if global_index is not None:
            global_index.close()
        if isinstance(ccd, SQLiteCCD):
            ccd.close()


# ---------------------------------------------------------------------------
# Getitem inputs
# ---------------------------------------------------------------------------


def chain_template_input(
    chain: Chain, tps: TemplatePreprocessorSettings
) -> ChainTemplateInput | None:
    """The template input of a query chain at getitem (after prepare_data), or None
    if it has no template source or its alignment was found unusable."""
    if chain.molecule_type not in tps.moltypes:
        return None
    query_sequence = (chain.sequence or "").upper()
    if chain.template_alignment_file_path is not None:
        path = Path(chain.template_alignment_file_path).resolve()
        # A hit table that was not prepared is rejected by the reader
        prepared = tps.run_alignment_paths.get(
            m8_override_key(path, query_sequence), str(path)
        )
        if prepared is None:
            return None
        return ChainTemplateInput(alignment_key=prepared, query_sequence=query_sequence)
    if chain.template_cif_paths:
        return ChainTemplateInput(
            alignment_key=None,
            query_sequence=query_sequence,
            cif_paths=tuple(Path(p) for p in chain.template_cif_paths),
            # The query format rejects None chain IDs
            cif_chain_ids=(
                tuple(cast("list[str]", chain.template_cif_chain_ids))
                if chain.template_cif_chain_ids
                else None
            ),
        )
    return None


# ---------------------------------------------------------------------------
# Template structures given directly
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class _CifDirectHit:
    """A chain of a directly given template structure, aligned to the query."""

    label_chain_id: str
    score: float
    idx_map: np.ndarray

    def to_candidate(self, row_index: int, cif_path: Path) -> TemplateCandidate:
        stem = Path(cif_path).name.split(".")[0]
        return TemplateCandidate(
            template_id=f"{stem}_{self.label_chain_id}",
            pdb_id=stem,
            auth_chain_id="",
            label_chain_id=self.label_chain_id,
            row_index=row_index,
            release_date=None,
            idx_map=self.idx_map,
            hit_name=f"{Path(cif_path).name}:{self.label_chain_id}",
            cif_path=Path(cif_path),
        )


def _chain_residues(
    atom_array_chain: AtomArray[Any], letters: OneLetterTable
) -> tuple[str, np.ndarray]:
    """One letter and residue ID per residue of a chain."""
    try:
        sequence = chain_sequence_from_atom_array(atom_array_chain, letters)
        return sequence, np.arange(1, len(sequence) + 1)
    except ChainRuleError:
        pass
    chain = select_single_residue_per_res_id(atom_array_chain)
    starts = np.flatnonzero(
        np.concatenate(([True], chain.res_id[1:] != chain.res_id[:-1]))
    )
    names = chain.res_name[starts]
    sequence = "".join(letters.get(str(name), UNKNOWN_LETTER) for name in names)
    return sequence, chain.res_id[starts].astype(np.int64)


def _align_cif_chain(
    query_sequence: str, atom_array_chain: AtomArray[Any], letters: OneLetterTable
) -> tuple[float, np.ndarray] | None:
    """Aligns a template chain to the query with Kalign: the score (sequence identity
    over the aligned query residues times query coverage) and the ``(query residue
    ID, template residue ID)`` pairs, or None if no residue pairs."""
    sequence, res_ids = _chain_residues(atom_array_chain, letters)
    if not query_sequence or not sequence:
        return None
    query_aligned, template_aligned = run_kalign([query_sequence, sequence])[:2]
    q = np.frombuffer(query_aligned.encode("ascii"), dtype="S1")
    t = np.frombuffer(template_aligned.encode("ascii"), dtype="S1")
    q_res = q != b"-"
    t_res = t != b"-"
    paired = q_res & t_res
    if not paired.any():
        return None
    q_index = np.cumsum(q_res) - 1
    t_index = np.cumsum(t_res) - 1
    seq_id = float(np.sum(q[paired] == t[paired])) / max(int(q_res.sum()), 1)
    q_cov = float(paired.sum()) / len(query_sequence)
    idx_map = np.stack([q_index[paired] + 1, res_ids[t_index[paired]]], axis=1).astype(
        np.int64
    )
    idx_map.setflags(write=False)
    return seq_id * q_cov, idx_map


def _cif_protein_chains(
    path: Path,
    ccd: CCDLike,
    chain_cache: TemplateChainCache | None,
) -> dict[str, AtomArray[Any]]:
    """The cleaned protein chains of a template structure file."""
    if chain_cache is not None:
        ids = chain_cache.chain_ids(path)
        if ids is not None:
            cached = {label: chain_cache.get(path, label) for label in ids}
            if all(chain is not None for chain in cached.values()):
                return cast("dict[str, AtomArray[Any]]", cached)
    chains = load_template_cif_chains(path, None, ccd, None)
    if chain_cache is not None and chains:
        chain_cache.put_file(path, chains)
    return chains


def _cif_direct_hit(
    path: Path,
    query_sequence: str,
    label: str | None,
    min_score: float | None,
    ccd: CCDLike,
    letters: OneLetterTable,
    chain_cache: TemplateChainCache | None,
) -> _CifDirectHit | None:
    """The named chain of a file (no threshold), or its best chain above
    ``min_score``."""
    try:
        chains = _cif_protein_chains(path, ccd, chain_cache)
    except Exception as e:
        logger.warning(
            "Template structure %s cannot be read and gives no templates: %s: %s",
            path,
            type(e).__name__,
            e,
        )
        return None
    labels = [label] if label is not None else list(chains)
    best = None
    for chain_label in labels:
        chain = chains.get(chain_label)
        if chain is None:
            continue
        try:
            aligned = _align_cif_chain(query_sequence, chain, letters)
        except Exception as e:
            logger.debug(f"Chain {chain_label} of {path} cannot be aligned: {e}")
            continue
        if aligned is None:
            continue
        score, idx_map = aligned
        if best is None or score > best.score:
            best = _CifDirectHit(chain_label, score, idx_map)
    if best is None:
        return None
    if min_score is not None and best.score < min_score:
        return None
    return best


_MEMO_MISS = object()


def build_cif_direct_candidates(
    chain_input: ChainTemplateInput,
    *,
    min_score: float,
    max_hits: int,
    ccd: CCDLike,
    letters: OneLetterTable,
    chain_cache: TemplateChainCache | None,
    memo: LRUMemo,
) -> list[TemplateCandidate]:
    """The template candidates of a chain whose template structures are given
    directly, paired with Kalign; no release date applies.

    With chain IDs: the named chains, in the given order, without a threshold.
    Without: each file's best chain by sequence identity times query coverage, files
    below ``min_score`` dropped, ranked by score (ties keep the input order).
    """
    query_sequence = (chain_input.query_sequence or "").upper()
    paths = chain_input.cif_paths or ()
    explicit = chain_input.cif_chain_ids is not None
    labels = (
        chain_input.cif_chain_ids
        if chain_input.cif_chain_ids is not None
        else (None,) * len(paths)
    )
    threshold = None if explicit else min_score

    hits: list[tuple[float, int, Path, _CifDirectHit]] = []
    for row_index, (path, label) in enumerate(zip(paths, labels, strict=True), start=1):
        path = Path(path)
        fkey = file_key(path)
        if fkey is None:
            continue
        memo_key = (fkey, query_sequence, label, threshold)
        hit = memo.lookup(memo_key, _MEMO_MISS)
        if hit is _MEMO_MISS:
            hit = _cif_direct_hit(
                path, query_sequence, label, threshold, ccd, letters, chain_cache
            )
            memo.remember(memo_key, hit)
        if hit is not None:
            hits.append((hit.score, row_index, path, hit))

    if not explicit:
        hits.sort(key=lambda h: -h[0])
    return [
        hit.to_candidate(row_index, path) for _, row_index, path, hit in hits[:max_hits]
    ]
