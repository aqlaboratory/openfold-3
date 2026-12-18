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

"""Tests for the template candidate provider: alignment outcomes, its per-process
caches (which must only memoize), pickling, and the template chain cache."""

import dataclasses
import logging
import os
import pickle
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray

from openfold3.core.data.io.sequence.template_alignment import AlignmentReaderSettings
from openfold3.core.data.io.sequence.template_alignment.base import (
    EMPTY_ALIGNMENT_MARKER,
)
from openfold3.core.data.pipelines.sample_processing import (
    template_candidates as tc,
)
from openfold3.core.data.pipelines.sample_processing.template_candidates import (
    CandidateResult,
    ChainTemplateInput,
    TemplateAlignmentLocator,
    TemplateCandidateProvider,
    TemplateChainCache,
)
from openfold3.core.data.primitives.sequence import template_hit_filter as thf
from openfold3.core.data.primitives.sequence.template_hit_filter import (
    TemplateHitFilter,
    TemplateHitFilterSettings,
)
from openfold3.core.data.resources.residues import RESTYPE_INDEX_3
from openfold3.projects.of3_all_atom.config.dataset_config_components import (
    TemplateCacheSettings,
)
from openfold3.tests.utils.template_helpers import (
    TRAINING_QUERY,
    FixtureRow,
    make_metadata,
    make_query_atom_array,
    make_training_dataset,
    match_mask,
    metadata_sqlite,
    write_a3m,
    write_alignment_store,
    write_sto,
    write_training_template_fixture,
)

AMINO = "ACDEFGHIKLMNPQRSTVWY"
FILENAME = "hmm_output.a3m"
TRAINING_READS = AlignmentReaderSettings(require_query=True, empty_requires_marker=True)
DATES = (date(1990, 1, 1), date(2000, 1, 1), date(2010, 1, 1), date(2020, 1, 1))


# ---------------------------------------------------------------------------
# Fixture alignments
# ---------------------------------------------------------------------------


def _alignment(seed: int, n_hits: int, *, L: int = 40, prefix: str = "h"):
    """A query, hit rows ``(name, description, aligned)`` and their metadata.

    Every hit is a mutated stretch of the query (so each is usable and distinct);
    a fifth of them have no structure array, and release dates cycle through
    ``DATES``.
    """
    rng = np.random.default_rng(seed)
    query = "".join(rng.choice(list(AMINO), size=L))
    rows, records = [], []
    for i in range(n_hits):
        a = int(rng.integers(0, L // 3))
        b = int(rng.integers(a + L // 2, L + 1))
        cols = []
        for j in range(L):
            if not a <= j < b:
                cols.append("-")
            elif rng.random() < 0.4:
                cols.append(str(rng.choice(list(AMINO))))
            else:
                cols.append(query[j])
        aligned = "".join(cols)
        letters = aligned.replace("-", "")
        pdb_id = f"{seed % 9 + 1}{prefix}{i:02d}"
        rows.append(
            (
                f"{pdb_id}_A/1-{len(letters)}",
                f"mol:protein length:{len(letters)}",
                aligned,
            )
        )
        records.append(
            make_metadata(
                pdb_id,
                "A",
                "A",
                letters,
                release_date=DATES[i % len(DATES)],
                has_array=i % 5 != 4,
            )
        )
    return query, rows, records


def _write_rep(root: Path, key: str, query: str, rows) -> Path:
    return write_a3m(root / key / FILENAME, [("query", "", query), *rows])


def _write_sto_rep(path: Path, query: str, rows) -> Path:
    fixture_rows = [FixtureRow("query", query, "query")] + [
        FixtureRow(name, aligned, description) for name, description, aligned in rows
    ]
    return write_sto(path, fixture_rows, rf=match_mask(query))


@pytest.fixture
def reps(tmp_path):
    """Two representatives under one raw alignment directory, with one metadata
    index of all their hits."""
    root = tmp_path / "alignments"
    out = {}
    records = []
    for seed, key, n_hits in ((1, "rep_a", 30), (2, "rep_b", 12)):
        query, rows, recs = _alignment(seed, n_hits, prefix=key[-1])
        _write_rep(root, key, query, rows)
        out[key] = (query, rows)
        records += recs
    metadata_path = metadata_sqlite(tmp_path, records)
    return root, metadata_path, out


def _provider(
    root,
    metadata_path,
    *,
    structure_mode="arrays",
    reader_settings=TRAINING_READS,
    store_path=None,
    metadata_paths=None,
) -> TemplateCandidateProvider:
    return TemplateCandidateProvider(
        locator=TemplateAlignmentLocator(
            store_path=store_path,
            root=root,
            filenames=(FILENAME,) if root is not None else (),
        ),
        metadata_paths=metadata_paths or [metadata_path],
        filter=TemplateHitFilter(
            TemplateHitFilterSettings(),
            structure_mode=structure_mode,
        ),
        reader_settings=reader_settings,
        cache_settings=TemplateCacheSettings(),
    )


def _value(result: CandidateResult):
    """A comparable value of a result (candidates compare by identity)."""
    return result.query_sequence, [
        (c.uid, c.hit_name, c.release_date, c.idx_map.tolist())
        for c in result.candidates
    ]


QUERIES = [
    (key, cutoff, max_hits)
    for key in ("rep_a", "rep_b")
    for cutoff in (None, date(2005, 1, 1), date(1995, 6, 1))
    for max_hits in (1, 4, 20)
]


# ---------------------------------------------------------------------------
# Selection through the provider
# ---------------------------------------------------------------------------


def test_candidates_follow_the_cutoff_and_the_structure_mode(reps):
    root, metadata_path, data = reps
    provider = _provider(root, metadata_path)
    query, rows = data["rep_a"]
    result = provider.get_candidate_result(ChainTemplateInput("rep_a"), None, 20)
    assert result.query_sequence == query
    assert len(result.candidates) == 20
    assert all(c.row_index % 5 != 0 for c in result.candidates)  # no array: skipped
    assert [c.hit_name for c in result.candidates] == [
        rows[c.row_index - 1][0] for c in result.candidates
    ]

    cutoff = date(2000, 1, 1)
    early = provider.get_candidate_result(ChainTemplateInput("rep_a"), cutoff, 20)
    assert early.candidates
    assert all(c.release_date <= cutoff for c in early.candidates)
    assert len(early.candidates) < len(result.candidates)

    cif_mode = _provider(root, metadata_path, structure_mode="cif")
    with_cif = cif_mode.get_candidate_result(ChainTemplateInput("rep_a"), None, 30)
    assert len(with_cif.candidates) == 30


def test_chains_of_one_entry_count_as_one_template_when_they_align_alike(tmp_path):
    """The chains of a homodimer template are one template, not two.

    An entry's chains are separate rows of a hit table, named by author chain ID.
    Chains of one entity align the same way, so they hold the same template letter
    at every query position and the first of them stands for all; a chain of
    another entity differs and is a template of its own.
    """
    query = AMINO * 2
    homodimer = query[:30]
    other_entity = "W" + query[1:30]
    rows, records = [], []
    for chain, sequence in (("A", homodimer), ("B", homodimer), ("C", other_entity)):
        rows.append(
            (
                f"1hom_{chain}/1-{len(sequence)}",
                f"mol:protein length:{len(sequence)}",
                sequence + "-" * (len(query) - len(sequence)),
            )
        )
        records.append(make_metadata("1hom", chain, chain, sequence, entity_id=1))
    root = tmp_path / "alignments"
    _write_rep(root, "rep", query, rows)
    provider = _provider(root, metadata_sqlite(tmp_path, records))

    result = provider.get_candidate_result(ChainTemplateInput("rep"), None, 20)

    assert [c.template_id for c in result.candidates] == ["1hom_A", "1hom_C"]


def test_metadata_indices_are_looked_up_in_order(tmp_path):
    query, rows, records = _alignment(3, 3)
    root = tmp_path / "alignments"
    _write_rep(root, "rep", query, rows)
    # The first index has the first hit's chain without an array
    first = metadata_sqlite(
        tmp_path,
        [dataclasses.replace(records[0], has_array=False)],
        name="first.sqlite",
    )
    second = metadata_sqlite(tmp_path, records, name="second.sqlite")
    provider = _provider(root, None, metadata_paths=[first, second])
    result = provider.get_candidate_result(ChainTemplateInput("rep"), None, 20)
    assert [c.row_index for c in result.candidates] == [1, 2, 3]
    only_first = _provider(root, first)
    assert not only_first.get_candidate_result(
        ChainTemplateInput("rep"), None, 20
    ).candidates


def test_inference_query_sequence(tmp_path):
    query, rows, records = _alignment(4, 6)
    metadata_path = metadata_sqlite(tmp_path, records)
    with_query = write_a3m(tmp_path / "with_query.a3m", [("query", "", query), *rows])
    no_query = write_a3m(tmp_path / "no_query.a3m", rows)
    provider = _provider(
        None,
        metadata_path,
        reader_settings=AlignmentReaderSettings(),
        structure_mode=None,
    )
    for path in (with_query, no_query):
        ci = ChainTemplateInput(str(path), query_sequence=query.lower())
        result = provider.get_candidate_result(ci, None, 20)
        assert result.query_sequence == query
        assert len(result.candidates) == 6

    # Row 0 must equal the chain sequence exactly
    other = ChainTemplateInput(str(with_query), query_sequence="M" + query[1:])
    assert provider.get_candidate_result(other, None, 20) == CandidateResult((), None)


# ---------------------------------------------------------------------------
# Alignment outcomes
# ---------------------------------------------------------------------------


def test_missing_alignment(reps, caplog):
    root, metadata_path, _ = reps
    provider = _provider(root, metadata_path)
    with caplog.at_level(logging.WARNING, logger=tc.logger.name):
        result = provider.get_candidate_result(ChainTemplateInput("rep_x"), None, 4)
    assert result == CandidateResult((), None)
    assert "rep_x" in caplog.text
    # A chain without a representative has no alignment
    assert provider.get_candidate_result(
        ChainTemplateInput(None), None, 4
    ) == CandidateResult((), None)


def _empty_rep(root: Path, key: str, *, marker: bool) -> Path:
    path = root / key / FILENAME
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    if marker:
        (path.parent / EMPTY_ALIGNMENT_MARKER).write_text("")
    return path


def test_empty_raw_alignments(reps, caplog):
    """A 0-byte file with the marker has no hits; without it, a warning."""
    root, metadata_path, _ = reps
    _empty_rep(root, "marked", marker=True)
    _empty_rep(root, "unmarked", marker=False)
    provider = _provider(root, metadata_path)
    with caplog.at_level(logging.WARNING, logger=tc.logger.name):
        marked = provider.get_candidate_result(ChainTemplateInput("marked"), None, 4)
        assert not caplog.records
        unmarked = provider.get_candidate_result(
            ChainTemplateInput("unmarked"), None, 4
        )
    assert marked == unmarked == CandidateResult((), None)
    assert len(caplog.records) == 1 and "unmarked" in caplog.records[0].getMessage()


def test_store_outcomes(tmp_path):
    query, rows, records = _alignment(6, 8)
    sources = tmp_path / "sources"
    ok = _write_sto_rep(sources / "1aaa_A" / "hmm_output.sto", query, rows)
    marked = _empty_rep(sources, "1bbb_A", marker=True)
    store = write_alignment_store(
        tmp_path / "store.sqlite", {"1aaa_A": ok, "1bbb_A": marked}
    )
    metadata_path = metadata_sqlite(tmp_path, records)
    provider = _provider(None, metadata_path, store_path=store)
    result = provider.get_candidate_result(ChainTemplateInput("1aaa_A"), None, 20)
    assert result.query_sequence == query and result.candidates
    assert provider.get_candidate_result(
        ChainTemplateInput("1bbb_A"), None, 20
    ) == CandidateResult((), None)

    raw = _provider(sources, metadata_path)
    raw.locator.filenames = ("hmm_output.sto",)
    raw_result = raw.get_candidate_result(ChainTemplateInput("1aaa_A"), None, 20)
    assert _value(raw_result) == _value(result)


# ---------------------------------------------------------------------------
# Caches only memoize
# ---------------------------------------------------------------------------


def _run_queries(provider, queries):
    return [
        _value(
            provider.get_candidate_result(
                ChainTemplateInput(key, entity_id=1), cutoff, max_hits
            )
        )
        for key, cutoff, max_hits in queries
    ]


@patch.object(thf, "INITIAL_ROWS", 4)
def test_caches_on_and_off_give_the_same_candidates(reps):
    """Cached scan states, extended or scanned again from scratch for a later query
    that needs more rows, give the results of an uncached provider."""
    root, metadata_path, _ = reps
    order = [QUERIES[i] for i in np.random.default_rng(0).permutation(len(QUERIES))]
    order = order + order[::-1]
    on = _run_queries(_provider(root, metadata_path), order)
    with patch.object(tc, "REP_CACHE_MAX_ENTRIES", 0):
        off_provider = _provider(root, metadata_path)
        off = _run_queries(off_provider, order)
    assert not off_provider._rep_states
    assert on == off


def test_pickled_provider_carries_paths_and_settings(reps):
    root, metadata_path, _ = reps
    provider = _provider(root, metadata_path)
    size = len(pickle.dumps(provider))
    expected = _run_queries(provider, QUERIES)
    data = pickle.dumps(provider)
    assert len(data) == size
    assert b"Connection" not in data
    clone = pickle.loads(data)
    assert not clone._rep_states
    assert _run_queries(clone, QUERIES) == expected


# ---------------------------------------------------------------------------
# Template chain cache
# ---------------------------------------------------------------------------


def _atoms(n: int, chain_id: str = "A") -> AtomArray:
    atoms: AtomArray = AtomArray(n)
    atoms.chain_id = np.full(n, chain_id)
    atoms.res_id = np.arange(1, n + 1)
    return atoms


def test_chain_cache(tmp_path):
    path = tmp_path / "1abc.cif"
    path.write_text("x")
    a, b = _atoms(10, "A"), _atoms(20, "B")
    one_entry = tc._atom_array_nbytes(b) + tc.CHAIN_ENTRY_OVERHEAD
    cache = TemplateChainCache(10 * one_entry)
    assert cache.get(path, "A") is None and cache.chain_ids(path) is None
    cache.put_file(path, {"A": a, "B": b})
    assert cache.get(path, "A") is a and cache.get(path, "B") is b
    assert cache.chain_ids(path) == ("A", "B")

    # A rewritten file is a different key
    path.write_text("xy")
    assert cache.get(path, "A") is None

    # Least recently used entries go first
    small = TemplateChainCache(one_entry + 2 * tc.CHAIN_ENTRY_OVERHEAD)
    other = tmp_path / "2abc.cif"
    other.write_text("x")
    small.put_file(path, {"B": b})
    small.put_file(other, {"B": b})
    assert small.get(other, "B") is b and small.get(path, "B") is None

    # A chain larger than the bound is not cached, nor the file's chain list
    tiny = TemplateChainCache(tc.CHAIN_ENTRY_OVERHEAD + 8)
    tiny.put_file(path, {"A": a})
    assert tiny.get(path, "A") is None and tiny.chain_ids(path) is None


# ---------------------------------------------------------------------------
# Datasets and dataloader workers
# ---------------------------------------------------------------------------


class _TemplateFeatures(torch.utils.data.Dataset):
    """The template features of one fixture datapoint, as a torch dataset."""

    def __init__(self, dataset, n: int) -> None:
        self.dataset = dataset
        self.n = n
        self.atom_array = make_query_atom_array(
            {"A": TRAINING_QUERY, "B": TRAINING_QUERY}
        )

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int):
        self.dataset.n_tokens = 2 * len(TRAINING_QUERY)
        features = self.dataset.create_template_features("1qry", self.atom_array)
        return features, os.getpid()


def test_dataset_in_dataloader_workers(tmp_path, template_ccd_sqlite):
    """Workers open the template files lazily and give the in-process features."""
    fixture = write_training_template_fixture(tmp_path, template_ccd_sqlite)
    dataset = make_training_dataset(
        fixture, "ValidationPDBDataset", template={"take_top_k": True}
    )
    expected, _ = _TemplateFeatures(dataset, 1)[0]
    restype = expected["template_restype"].numpy()
    # 1abc, 2def and 5mno, in both chains
    assert (restype != RESTYPE_INDEX_3["GAP"]).any(axis=1).sum() == 3

    loader = torch.utils.data.DataLoader(
        _TemplateFeatures(dataset, 4),
        batch_size=None,
        num_workers=2,
        multiprocessing_context="fork",
    )
    results = list(loader)

    assert {pid for _, pid in results} - {os.getpid()}
    for features, _ in results:
        for name, value in expected.items():
            np.testing.assert_array_equal(features[name], value)
