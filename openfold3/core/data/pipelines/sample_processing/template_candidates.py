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

"""Template candidates of query chains, and how they are sampled.

The provider holds paths and settings only, so it pickles small; connections and
caches are opened lazily per process. The caches only memoize and nothing here but
the sampler draws random numbers. A missing, empty or unreadable alignment gives its
chains no templates, with a warning.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import os
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import biotite.structure as struc
import numpy as np
from biotite.structure import AtomArray

from openfold3.core.data.io.sequence.template_alignment import (
    AlignmentErrorReason,
    AlignmentReader,
    AlignmentReadError,
    AlignmentReaderSettings,
    AlignmentSource,
    AlignmentStore,
    check_alignment_store,
    open_alignment_reader,
)
from openfold3.core.data.io.structure.ccd_sqlite import SQLiteCCD, open_ccd
from openfold3.core.data.io.structure.template_metadata import (
    DictTemplateMetadataIndex,
    OverlayTemplateMetadataIndex,
    SQLiteTemplateMetadataIndex,
    StructureMode,
    TemplateMetadataIndex,
    TemplateMetadataInfo,
    check_template_metadata_index,
    structure_available,
)
from openfold3.core.data.primitives.quality_control.logging_utils import (
    log_runtime_memory,
)
from openfold3.core.data.primitives.sequence.template_hit_filter import (
    QueryMismatchError,
    RepScanState,
    TemplateHitFilter,
    new_rep_scan_state,
)
from openfold3.core.data.primitives.structure.template import TemplateCandidate
from openfold3.core.data.resources.ccd_one_letter import (
    LazyOneLetterTable,
    OneLetterTable,
)

if TYPE_CHECKING:
    from openfold3.core.data.io.structure.ccd_sqlite import CCDLike
    from openfold3.projects.of3_all_atom.config.dataset_config_components import (
        TemplateCacheSettings,
    )

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Query chains
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class ChainTemplateInput:
    """Where the templates of one query chain come from.

    ``alignment_key`` is the alignment representative ID (training) or the absolute
    alignment path (inference). Copies of one ``entity_id`` share one draw (training
    only). ``query_sequence`` is checked against the alignment's query row
    (inference only). ``cif_paths`` (with optional ``cif_chain_ids``) give template
    structures directly, bypassing alignments and the hit filter.
    """

    alignment_key: str | None
    entity_id: int | None = None
    query_sequence: str | None = None
    cif_paths: tuple[Path, ...] | None = None
    cif_chain_ids: tuple[str, ...] | None = None

    @property
    def cache_key(self) -> tuple[Any, ...]:
        """Chains with equal keys get equal candidate lists."""
        return (
            self.alignment_key,
            self.query_sequence,
            self.cif_paths,
            self.cif_chain_ids,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class CandidateResult:
    """The selected templates of one query chain, in alignment order, and the query
    sequence they were selected for (None if the alignment was missing or unusable)."""

    candidates: tuple[TemplateCandidate, ...]
    query_sequence: str | None


_NO_CANDIDATES = CandidateResult((), None)


def query_matches(
    chain_atoms: AtomArray[Any], query_sequence: str, letters: OneLetterTable
) -> bool:
    """Whether every residue of a query chain's atoms lies in ``1..len(query)`` and
    its one-letter code equals the query's letter there (``X`` on either side
    matches)."""
    if len(chain_atoms) == 0:
        return True
    starts: np.ndarray = struc.get_residue_starts(chain_atoms)
    res_id = chain_atoms.res_id[starts]
    if res_id.min() < 1 or res_id.max() > len(query_sequence):
        return False
    query = np.array(list(query_sequence))[res_id - 1]
    chain = np.array([letters.get(name, "X") for name in chain_atoms.res_name[starts]])
    return bool(np.all((query == chain) | (query == "X") | (chain == "X")))


# ---------------------------------------------------------------------------
# Release-date cutoff
# ---------------------------------------------------------------------------


def compute_release_date_cutoff(
    q: date | datetime | str | None,
    max_release_date: date | None,
    min_release_date_diff_days: int | None,
) -> date | None:
    """The latest template release date allowed for a query (inclusive), or None.

    The earlier of ``max_release_date`` and the query release date ``q`` (a date or
    a cache's ``"YYYY-MM-DD"`` string) minus ``min_release_date_diff_days``.
    """
    if min_release_date_diff_days is None:
        return max_release_date
    if q is None:
        raise ValueError(
            "min_release_date_diff_days is set, but the query has no release date"
        )
    if isinstance(q, str):
        q = datetime.strptime(q, "%Y-%m-%d").date()
    elif isinstance(q, datetime):
        q = q.date()
    elif not isinstance(q, date):
        raise TypeError(f"Unsupported query release date {q!r} ({type(q).__name__})")
    cutoff = q - timedelta(days=min_release_date_diff_days)
    return cutoff if max_release_date is None else min(max_release_date, cutoff)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def draw_rngs(
    rng: np.random.Generator, draw_keys: Iterable[str]
) -> dict[str, np.random.Generator]:
    """One child generator of ``rng`` per draw key, spawned in sorted key order.

    Called once per sample with the draw keys of all its chain inputs, so a key's
    generator depends neither on the crop nor on which chains get templates.
    """
    keys = sorted(set(draw_keys))
    return dict(zip(keys, rng.spawn(len(keys)), strict=True))


@log_runtime_memory(runtime_dict_key="runtime-template-proc-sample", multicall=True)  # type: ignore[untyped-decorator, misc]
def sample_template_candidates(
    candidates: Sequence[TemplateCandidate],
    n_templates: int,
    take_top_k: bool,
    rng: np.random.Generator | None,
) -> list[TemplateCandidate]:
    """Draws the templates of one entity, in slot order.

    With ``take_top_k``, the first ``n_templates`` candidates. Otherwise
    ``k = min(j, n_templates)`` with ``j`` uniform in ``0..len(candidates)``, and
    ``k`` candidates drawn without replacement, in draw order. ``rng`` is unused (and
    may be None) with ``take_top_k`` or no slots.
    """
    n = len(candidates)
    if n_templates <= 0:
        return []
    if take_top_k:
        return list(candidates[:n_templates])
    if rng is None:
        raise ValueError("A random generator is needed to draw templates")
    k = min(int(rng.integers(0, n + 1)), n_templates)
    if k == 0:
        return []
    return [candidates[i] for i in rng.choice(n, size=k, replace=False)]


# ---------------------------------------------------------------------------
# Structure mode and resource checks
# ---------------------------------------------------------------------------


def template_structure_mode(paths: Any) -> StructureMode | None:
    """The template structure source of validated training dataset paths, or None
    without templates (the config requires all template paths or none)."""
    if paths.template_structure_array_directory is not None:
        return "arrays"
    if paths.template_structures_directory is not None:
        return "cif"
    return None


def check_single_template_structure_mode(dataset_configs: Sequence[Any]) -> None:
    """Checks that all training datasets with templates use one structure mode."""
    modes: dict[str, list[str]] = {}
    for i, config in enumerate(dataset_configs):
        paths = getattr(config, "dataset_paths", None)
        mode = None if paths is None else template_structure_mode(paths)
        if mode is not None:
            name = getattr(config, "name", None) or f"dataset {i}"
            modes.setdefault(mode, []).append(name)
    if len(modes) > 1:
        detail = "; ".join(
            f"{mode}: {', '.join(names)}" for mode, names in sorted(modes.items())
        )
        raise ValueError(
            "All datasets of a training run must read template structures the same "
            "way, from structure arrays (template_structure_array_directory) or from "
            f"mmCIF files (template_structures_directory). Found {detail}."
        )


def check_template_resources(paths: Any, structure_mode: StructureMode) -> None:
    """Checks a dataset's template files once, in the process that builds it, and
    closes them again so that no connection exists when workers start."""
    # Arrays mode does not use the CCD
    ccd_path = paths.ccd_file
    ccd = (
        open_ccd(ccd_path) if structure_mode == "cif" and ccd_path is not None else None
    )
    try:
        info = check_template_metadata_index(
            paths.template_metadata_path,
            mode=structure_mode,
            template_file_format=paths.template_file_format,
            ccd=ccd,
        )
        logger.info(
            f"Template metadata index {paths.template_metadata_path}: snapshot date "
            f"{info.snapshot_date}"
        )
        if paths.template_alignment_db_path is not None:
            check_alignment_store(paths.template_alignment_db_path)
    finally:
        if isinstance(ccd, SQLiteCCD):
            ccd.close()


# ---------------------------------------------------------------------------
# Alignment locator
# ---------------------------------------------------------------------------


class TemplateAlignmentLocator:
    """Finds the template alignment of a key: an absolute key is the file itself,
    else an entry of the PDB alignment store (``store_path``) or the first existing
    ``root/<key>/<filename>`` of ``filenames``."""

    def __init__(
        self,
        *,
        store_path: Path | None = None,
        root: Path | None = None,
        filenames: Sequence[str] = (),
    ) -> None:
        self.store_path = None if store_path is None else Path(store_path)
        self.root = None if root is None else Path(root)
        self.filenames = tuple(filenames)
        self._store: AlignmentStore | None = None

    def resolve(self, alignment_key: str | None) -> AlignmentSource | None:
        """The alignment of a key, or None if there is none."""
        if alignment_key is None:
            return None
        if os.path.isabs(alignment_key):
            paths = [Path(alignment_key)]
        elif self.store_path is not None:
            if self._store is None:
                self._store = AlignmentStore(self.store_path)
            if not self._store.has_entry(alignment_key):
                return None
            return self._store.source(alignment_key)
        elif self.root is not None:
            paths = [self.root / alignment_key / name for name in self.filenames]
        else:
            raise AlignmentReadError(
                AlignmentErrorReason.RELATIVE_KEY,
                f"template alignment key {alignment_key!r} is not an absolute path, "
                "and no alignment store or directory is configured",
            )
        for path in paths:
            try:
                return AlignmentSource.from_file(path)
            except (FileNotFoundError, NotADirectoryError):
                continue
        return None


# ---------------------------------------------------------------------------
# Template chain cache
# ---------------------------------------------------------------------------

#: Estimated bytes per template chain cache entry beyond its arrays
CHAIN_ENTRY_OVERHEAD = 512
#: Key of the entry listing the chains of a file
_ALL_CHAINS = "*"


def _atom_array_nbytes(atom_array: AtomArray[Any]) -> int:
    n = 0 if atom_array.coord is None else atom_array.coord.nbytes
    for category in atom_array.get_annotation_categories():
        n += atom_array.get_annotation(category).nbytes
    if atom_array.bonds is not None:
        # Three integers per bond
        n += atom_array.bonds.get_bond_count() * 3 * 8
    return n


def file_key(path: Path | str) -> tuple[str, int, int] | None:
    realpath = os.path.realpath(path)
    try:
        st = os.stat(realpath)
    except OSError:
        return None
    return (realpath, st.st_size, st.st_mtime_ns)


class TemplateChainCache:
    """Per-process LRU cache of parsed, cleaned template chains, bounded in bytes.

    Keyed by the file's real path, size and mtime (a rewritten file is never served)
    and the chain ID, plus one entry per file listing its chain IDs. Cached chains
    are shared: callers must not modify them.
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = int(max_bytes)
        self._entries: OrderedDict[tuple[str, int, int, str], tuple[Any, int]] = (
            OrderedDict()
        )
        self._nbytes = 0

    def _lookup(self, key: tuple[str, int, int, str]) -> Any:
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def get(self, path: Path | str, chain_id: str) -> AtomArray[Any] | None:
        """The cached chain of a file, or None."""
        fkey = file_key(path)
        return None if fkey is None else self._lookup((*fkey, chain_id))

    def chain_ids(self, path: Path | str) -> tuple[str, ...] | None:
        """The IDs of the chains of a file, or None unless every chain of the file
        is cached."""
        fkey = file_key(path)
        if fkey is None:
            return None
        all_key = (*fkey, _ALL_CHAINS)
        ids: tuple[str, ...] | None = self._lookup(all_key)
        if ids is None:
            return None
        if any((*fkey, chain_id) not in self._entries for chain_id in ids):
            # A chain of the file was dropped since
            self._nbytes -= self._entries.pop(all_key)[1]
            return None
        return ids

    def _put(self, key: tuple[str, int, int, str], value: Any, nbytes: int) -> None:
        old = self._entries.pop(key, None)
        if old is not None:
            self._nbytes -= old[1]
        self._entries[key] = (value, nbytes)
        self._nbytes += nbytes

    def put_file(self, path: Path | str, chains: Mapping[str, AtomArray[Any]]) -> None:
        """Caches the chains parsed from one file."""
        if self.max_bytes <= 0:
            return
        fkey = file_key(path)
        if fkey is None:
            return
        sizes = {
            chain_id: _atom_array_nbytes(atom_array) + CHAIN_ENTRY_OVERHEAD
            for chain_id, atom_array in chains.items()
        }
        if all(nbytes <= self.max_bytes for nbytes in sizes.values()):
            ids = tuple(chains)
            # Put first, so that it is dropped before the file's chains
            self._put(
                (*fkey, _ALL_CHAINS),
                ids,
                CHAIN_ENTRY_OVERHEAD + sum(len(i) for i in ids),
            )
        for chain_id, atom_array in chains.items():
            if sizes[chain_id] <= self.max_bytes:
                self._put((*fkey, chain_id), atom_array, sizes[chain_id])
        while self._nbytes > self.max_bytes and self._entries:
            _, (_, nbytes) = self._entries.popitem(last=False)
            self._nbytes -= nbytes


class LRUMemo(OrderedDict[Any, Any]):
    """A dict that keeps its ``maxsize`` most recently used entries.

    ``lookup`` marks an entry as used; ``remember`` adds one and drops the least
    recently used entries beyond ``maxsize`` (0 keeps nothing).
    """

    def __init__(self, maxsize: int) -> None:
        super().__init__()
        self.maxsize = int(maxsize)

    def lookup(self, key: Any, default: Any = None) -> Any:
        if key not in self:
            return default
        self.move_to_end(key)
        return self[key]

    def remember(self, key: Any, value: Any) -> None:
        if self.maxsize <= 0:
            return
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.maxsize:
            self.popitem(last=False)


# ---------------------------------------------------------------------------
# Candidate provider
# ---------------------------------------------------------------------------

#: Bounds of the per-process cache of alignment scan states
REP_CACHE_MAX_BYTES = 64 * 2**20
REP_CACHE_MAX_ENTRIES = 1024
#: Candidate lists kept for chains whose template structures are given directly
CIF_DIRECT_MEMO_SIZE = 64


class _RescanNeeded(Exception):
    """A cached scan state needs more rows than it holds, and no reader is open."""


def _no_reader(state: RepScanState) -> AlignmentReader:
    raise _RescanNeeded


class TemplateCandidateProvider:
    """Selects the template candidates of query chains from their alignments.

    Per process it keeps an LRU cache of alignment scan states (a state that needs
    more rows than it holds is dropped and the alignment scanned again), the
    template chain cache and a memo of directly given template structures.
    ``metadata_paths`` are looked up in order; ``global_metadata_view`` wraps the
    first (inference). ``letters_from_ccd`` takes the one-letter table from the CCD
    (inference without a global metadata index).
    """

    def __init__(
        self,
        *,
        locator: TemplateAlignmentLocator,
        metadata_paths: Sequence[Path],
        filter: TemplateHitFilter,
        reader_settings: AlignmentReaderSettings,
        cache_settings: TemplateCacheSettings,
        cif_direct_min_score: float = 0.1,
        global_metadata_view: (
            Callable[[TemplateMetadataIndex], TemplateMetadataIndex] | None
        ) = None,
        ccd_file_path: Path | None = None,
        letters_from_ccd: bool = False,
    ) -> None:
        if not metadata_paths and not letters_from_ccd:
            raise ValueError("A template candidate provider needs a metadata index")
        self.locator = locator
        self.metadata_paths = tuple(Path(p) for p in metadata_paths)
        self.filter = filter
        self.reader_settings = reader_settings
        self.cache_settings = cache_settings
        self.cif_direct_min_score = cif_direct_min_score
        self.global_metadata_view = global_metadata_view
        self.ccd_file_path = None if ccd_file_path is None else Path(ccd_file_path)
        self.letters_from_ccd = letters_from_ccd
        self._init_process_state()

    def _init_process_state(self) -> None:
        self._pid = os.getpid()
        self._metadata: TemplateMetadataIndex | None = None
        self._letters: OneLetterTable | None = None
        self._rep_states: OrderedDict[
            tuple[Path, str | None, str | None], RepScanState
        ] = OrderedDict()
        self._chain_cache: TemplateChainCache | None = None
        self._ccd: CCDLike | None = None
        self._cif_direct_memo = LRUMemo(CIF_DIRECT_MEMO_SIZE)

    def _check_pid(self) -> None:
        if os.getpid() != self._pid:
            self._init_process_state()

    # -- Properties ------------------------------------------------------------

    @property
    def metadata(self) -> TemplateMetadataIndex:
        """The template metadata index (several indices are looked up in order,
        preferring a record whose structure is available in the filter's mode)."""
        self._check_pid()
        if self._metadata is None and not self.metadata_paths:
            self._metadata = DictTemplateMetadataIndex(
                info=TemplateMetadataInfo(), letters=self.letters
            )
        if self._metadata is None:
            indices: list[TemplateMetadataIndex] = [
                SQLiteTemplateMetadataIndex(p) for p in self.metadata_paths
            ]
            if self.global_metadata_view is not None:
                indices[0] = self.global_metadata_view(indices[0])
            if len(indices) == 1:
                self._metadata = indices[0]
            else:
                mode = self.filter.structure_mode
                self._metadata = OverlayTemplateMetadataIndex(
                    *indices, prefer=lambda md: structure_available(md, mode)
                )
        return self._metadata

    @property
    def letters(self) -> OneLetterTable:
        """The one-letter table of the metadata records (read once per process)."""
        self._check_pid()
        if self._letters is None:
            if self.letters_from_ccd:
                ccd = self.ccd
                self._letters = (
                    ccd.letters
                    if isinstance(ccd, SQLiteCCD)
                    else LazyOneLetterTable(ccd)
                )
            else:
                self._letters = self.metadata.letters
        return self._letters

    @property
    def ccd(self) -> CCDLike:
        """The CCD of directly given template structures (opened once per
        process)."""
        self._check_pid()
        if self._ccd is None:
            self._ccd = open_ccd(self.ccd_file_path)
        return self._ccd

    @property
    def chain_cache(self) -> TemplateChainCache | None:
        """The template chain cache; None if ``template_chain_cache_max_bytes`` is
        0."""
        self._check_pid()
        max_bytes = self.cache_settings.template_chain_cache_max_bytes
        if max_bytes <= 0:
            return None
        if self._chain_cache is None:
            self._chain_cache = TemplateChainCache(max_bytes)
        return self._chain_cache

    # -- Candidates ------------------------------------------------------------

    def get_candidate_result(
        self,
        chain_input: ChainTemplateInput,
        release_date_cutoff: date | None,
        max_hits: int,
    ) -> CandidateResult:
        """At most ``max_hits`` candidates of a chain, released on or before the
        cutoff. A missing, empty or unusable alignment gives none, with a warning;
        read errors that may be transient (OSError, sqlite3.Error) raise."""
        self._check_pid()
        if max_hits < 0:
            raise ValueError(f"max_hits must be >= 0, got {max_hits}")
        if chain_input.cif_paths is not None:
            return self._cif_direct_result(chain_input, max_hits)
        try:
            return self._candidate_result(chain_input, release_date_cutoff, max_hits)
        finally:
            self._enforce_rep_cache_bounds()

    def _cif_direct_result(
        self, chain_input: ChainTemplateInput, max_hits: int
    ) -> CandidateResult:
        """The candidates of a chain whose template structures are given directly."""
        # Imported here: the inference module builds on this one
        from openfold3.core.data.pipelines.preprocessing.template_inference import (
            build_cif_direct_candidates,
        )

        candidates = build_cif_direct_candidates(
            chain_input,
            min_score=self.cif_direct_min_score,
            max_hits=max_hits,
            ccd=self.ccd,
            letters=self.letters,
            chain_cache=self.chain_cache,
            memo=self._cif_direct_memo,
        )
        return CandidateResult(tuple(candidates), chain_input.query_sequence)

    def _candidate_result(
        self,
        chain_input: ChainTemplateInput,
        cutoff: date | None,
        max_hits: int,
    ) -> CandidateResult:
        key = chain_input.alignment_key
        query = chain_input.query_sequence
        try:
            source = self.locator.resolve(key)
        except AlignmentReadError as e:
            return _alignment_unusable(str(key), e)
        if source is None:
            if key is not None:
                logger.warning(
                    "No template alignment for %s; its chains get no templates", key
                )
            return _NO_CANDIDATES
        label = source.key or str(source.path)
        try:
            return self._select(
                (source.path, source.key, query), source, query, cutoff, max_hits
            )
        except (AlignmentReadError, QueryMismatchError) as e:
            return _alignment_unusable(label, e)

    def _select(
        self,
        rep_key: tuple[Path, str | None, str | None],
        source: AlignmentSource,
        query: str | None,
        cutoff: date | None,
        max_hits: int,
    ) -> CandidateResult:
        state = self._rep_states.get(rep_key)
        if state is not None:
            self._rep_states.move_to_end(rep_key)
            try:
                candidates = self.filter.select(
                    state, cutoff, max_hits, self.metadata, _no_reader
                )
            except _RescanNeeded:
                del self._rep_states[rep_key]
            else:
                return CandidateResult(tuple(candidates), state.query_sequence)

        reader = open_alignment_reader(source, settings=self.reader_settings)
        try:
            if reader.empty_file:
                return _NO_CANDIDATES
            state = new_rep_scan_state(reader, query)
            candidates = self.filter.select(
                state, cutoff, max_hits, self.metadata, lambda _state: reader
            )
        finally:
            reader.close()
        if state.truncated_at is not None:
            logger.warning(
                "Template alignment %s is broken from hit row %d on; the rows "
                "before it are used",
                source.key or str(source.path),
                state.truncated_at,
            )
        self._rep_states[rep_key] = state
        return CandidateResult(tuple(candidates), state.query_sequence)

    def _enforce_rep_cache_bounds(self) -> None:
        """Drops least recently used scan states until the cache is within its
        bounds."""
        n_bytes = sum(state.nbytes for state in self._rep_states.values())
        for key in list(self._rep_states):
            if (
                len(self._rep_states) <= REP_CACHE_MAX_ENTRIES
                and n_bytes <= REP_CACHE_MAX_BYTES
            ):
                break
            n_bytes -= self._rep_states.pop(key).nbytes

    # -- Pickling ----------------------------------------------------------------

    def __getstate__(self) -> dict[str, Any]:
        state = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        state["filter"] = copy.copy(self.filter)
        state["filter"]._logged_row_errors = set()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._init_process_state()


def _alignment_unusable(label: str, error: Exception) -> CandidateResult:
    """Warns about an alignment that gives no candidates."""
    logger.warning(
        "Template alignment %s cannot be used (%s); its chains get no templates",
        label,
        error,
    )
    return _NO_CANDIDATES
