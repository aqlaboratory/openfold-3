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

"""Tests for the template candidate helpers: release-date cutoffs, the template
sampler and its random generators, the alignment locator, the query check, read errors
and the resource checks."""

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from biotite.structure import AtomArray

from openfold3.core.data.io.sequence.template_alignment import AlignmentReadError
from openfold3.core.data.io.sequence.template_alignment.sqlite_chunks import (
    AlignmentStoreVersionError,
)
from openfold3.core.data.io.structure.template_metadata import (
    TemplateMetadataVersionError,
)
from openfold3.core.data.pipelines.sample_processing.template import (
    process_template_structures_of3,
)
from openfold3.core.data.pipelines.sample_processing.template_candidates import (
    ChainTemplateInput,
    TemplateAlignmentLocator,
    check_template_resources,
    compute_release_date_cutoff,
    draw_rngs,
    query_matches,
    sample_template_candidates,
)
from openfold3.core.data.resources.residues import MoleculeType
from openfold3.tests.utils.template_helpers import (
    make_metadata,
    make_template_candidate,
    metadata_sqlite,
    synthetic_alignment,
    write_alignment_store,
    write_sto,
)

Q = date(2020, 6, 15)


def _candidates(n: int):
    return [
        make_template_candidate([[1, 1]], pdb_id=f"{i + 1:d}abc", row_index=i + 1)
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Release-date cutoff
# ---------------------------------------------------------------------------


def test_cutoff_is_query_date_minus_offset():
    cutoff = compute_release_date_cutoff(Q, None, 60)
    assert type(cutoff) is date
    # Inclusive: a template released on the cutoff is kept
    assert cutoff == Q - timedelta(days=60)


def test_cutoff_is_the_earlier_bound():
    assert compute_release_date_cutoff(Q, date(2020, 1, 1), 60) == date(2020, 1, 1)
    assert compute_release_date_cutoff(Q, date(2021, 1, 1), 60) == Q - timedelta(60)


# ---------------------------------------------------------------------------
# The sampler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 2, 4, 9])
def test_top_k_is_a_prefix(n):
    candidates = _candidates(n)
    out = sample_template_candidates(candidates, 4, True, None)
    assert out == candidates[: min(n, 4)]


def test_k_distribution():
    """P(k = j) = 1/21 for j < 4 and 17/21 for j = 4 (n = 20, 4 slots)."""
    candidates = _candidates(20)
    n_draws = 10_000
    counts = np.zeros(5, dtype=int)
    for ss in np.random.SeedSequence(12345).spawn(n_draws):
        k = len(
            sample_template_candidates(candidates, 4, False, np.random.default_rng(ss))
        )
        counts[k] += 1
    p = np.array([1, 1, 1, 1, 17]) / 21
    sigma = np.sqrt(n_draws * p * (1 - p))
    assert np.all(np.abs(counts - n_draws * p) <= 4 * sigma), counts
    # Frozen: a change of the sampler's draws shows here
    assert counts.tolist() == [490, 454, 460, 443, 8153]


def test_subset_is_drawn_without_replacement_in_draw_order():
    candidates = _candidates(10)
    for ss in np.random.SeedSequence(7).spawn(200):
        out = sample_template_candidates(
            candidates, 4, False, np.random.default_rng(ss)
        )
        uids = [c.uid for c in out]
        assert len(set(uids)) == len(uids)
        # Slot order is the order of the draw
        rng = np.random.default_rng(ss)
        k = min(int(rng.integers(0, 11)), 4)
        expected = [] if k == 0 else list(rng.choice(10, size=k, replace=False))
        assert [c.row_index - 1 for c in out] == expected


def test_draw_rngs_one_generator_per_key():
    keys = ["2|rep_b", "1|rep_a", "chain|C"]
    rngs = draw_rngs(np.random.default_rng(1), keys)
    assert sorted(rngs) == sorted(keys)
    values = {k: int(g.integers(0, 2**62)) for k, g in rngs.items()}
    assert len(set(values.values())) == 3
    # Duplicated or reordered keys give the same generators
    again = draw_rngs(np.random.default_rng(1), [*reversed(keys), keys[0]])
    assert {k: int(g.integers(0, 2**62)) for k, g in again.items()} == values


# ---------------------------------------------------------------------------
# Query chains
# ---------------------------------------------------------------------------


def _chain(res_ids):
    atoms = AtomArray(len(res_ids))
    atoms.res_id = np.asarray(res_ids)
    atoms.res_name = np.full(len(res_ids), "ALA")
    atoms.chain_id = np.full(len(res_ids), "A")
    return atoms


def test_query_matches():
    letters = {"ALA": "A", "MSE": "M"}
    assert query_matches(_chain([1, 1, 2, 10]), "A" * 10, letters)
    assert not query_matches(_chain([2, 11]), "A" * 10, letters)
    assert not query_matches(_chain([0, 3]), "A" * 10, letters)
    assert query_matches(_chain([]), "A" * 10, letters)
    # A different letter fails; X on either side and modified residues match
    assert not query_matches(_chain([1, 2]), "AK", letters)
    chain = _chain([1, 2, 3])
    chain.res_name[:] = ["MSE", "UNK", "ALA"]
    assert query_matches(chain, "MKX", letters)


def test_read_error_fails_sample():
    """Possibly transient read errors fail the sample instead of dropping the
    chain's templates."""

    def get_candidate_result(*args):
        raise OSError("EIO")

    provider = SimpleNamespace(
        letters={}, metadata=None, get_candidate_result=get_candidate_result
    )
    atoms = _chain([1, 2, 3, 4, 5])
    atoms.set_annotation("molecule_type_id", np.full(5, MoleculeType.PROTEIN))
    atoms.set_annotation("token_id", np.arange(5))
    with pytest.raises(OSError):
        process_template_structures_of3(
            atoms,
            4,
            False,
            1,
            {"A": ChainTemplateInput("rep1")},
            provider,
            None,
            20,
            None,
        )


# ---------------------------------------------------------------------------
# Alignment locator
# ---------------------------------------------------------------------------


def test_locator_raw_directory(tmp_path):
    root = tmp_path / "monomers"
    (root / "m1").mkdir(parents=True)
    (root / "m1" / "hmm_output.sto").write_text("x")
    (root / "m2").mkdir()
    (root / "m2" / "hmm_output.sto.zst").write_bytes(b"x")
    (root / "m2" / "hmm_output.sto").write_text("x")
    locator = TemplateAlignmentLocator(
        root=root, filenames=("hmm_output.sto.zst", "hmm_output.sto")
    )

    m2 = locator.resolve("m2")
    assert m2.kind == "file" and m2.path == root / "m2" / "hmm_output.sto.zst"
    assert locator.resolve("m1").path == root / "m1" / "hmm_output.sto"
    assert locator.resolve("m3") is None


def test_locator_absolute_key(tmp_path):
    path = tmp_path / "query.a3m"
    path.write_text(">query\nMK\n")
    locator = TemplateAlignmentLocator()
    assert locator.resolve(str(path)).path == path
    assert locator.resolve(str(tmp_path / "missing.a3m")) is None
    assert locator.resolve(None) is None
    with pytest.raises(AlignmentReadError, match="relative_key"):
        locator.resolve("rel.a3m")


def test_locator_store(tmp_path):
    sto = write_sto(tmp_path / "7abc_A.sto", synthetic_alignment(3), rf=None)
    store = write_alignment_store(tmp_path / "store.sqlite", {"7abc_A": sto})
    locator = TemplateAlignmentLocator(store_path=store)
    source = locator.resolve("7abc_A")
    assert source.kind == "sqlite" and source.key == "7abc_A"
    assert source.path == store
    assert locator.resolve("9xyz_B") is None


# ---------------------------------------------------------------------------
# Resource checks
# ---------------------------------------------------------------------------


def test_resources_reject_unusable_files(template_ccd_sqlite, tmp_path):
    # Built with another one-letter table than the CCD
    path = metadata_sqlite(
        tmp_path,
        [make_metadata("1abc", "A", "A", "MK")],
        letter_table_sha1="0" * 40,
        snapshot_date=date(2026, 1, 1),
    )
    paths = SimpleNamespace(
        template_metadata_path=path,
        template_alignment_db_path=None,
        template_file_format="cif",
        ccd_file=template_ccd_sqlite,
    )
    with pytest.raises(TemplateMetadataVersionError, match="one-letter table"):
        check_template_resources(paths, "cif")

    not_a_store = metadata_sqlite(tmp_path, [], name="other.sqlite")
    with pytest.raises(AlignmentStoreVersionError):
        check_template_resources(
            SimpleNamespace(
                **{
                    **vars(paths),
                    "template_file_format": "npz",
                    "template_alignment_db_path": not_a_store,
                }
            ),
            "arrays",
        )
