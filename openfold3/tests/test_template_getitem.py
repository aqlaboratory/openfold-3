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

"""End-to-end template features of a training datapoint.

A training dataset is built from a validated config over synthetic template inputs
(an alignment, a metadata index and structure arrays or mmCIF files); its template
features are computed for a homodimer, as the getitem does after cropping. The
features of the fixture are frozen as snapshots.
"""

import pickle
from datetime import date

import numpy as np
import pytest

from openfold3.core.data.io.structure.template_metadata import (
    TemplateMetadataVersionError,
)
from openfold3.core.data.resources.residues import RESTYPE_INDEX_3
from openfold3.tests.utils.template_helpers import (
    TRAINING_QUERY,
    make_query_atom_array,
    make_training_dataset,
    metadata_sqlite,
    write_training_template_fixture,
)

L = len(TRAINING_QUERY)
GAP = RESTYPE_INDEX_3["GAP"]


@pytest.fixture
def fixture(tmp_path, template_ccd_sqlite):
    return write_training_template_fixture(tmp_path, template_ccd_sqlite)


def _dimer(crop_b=None):
    atom_array = make_query_atom_array({"A": TRAINING_QUERY, "B": TRAINING_QUERY})
    if crop_b is not None:
        keep = (atom_array.chain_id == "A") | np.isin(atom_array.res_id, crop_b)
        atom_array = atom_array[keep]
        _, atom_array.token_position = np.unique(
            atom_array.token_id, return_inverse=True
        )
    return atom_array


def _template_features(dataset, atom_array, seed=7):
    dataset.n_tokens = len(np.unique(atom_array.token_id))
    np.random.seed(seed)
    return dataset.create_template_features("1qry", atom_array)


def _n_nonempty_slots(features, tokens=slice(0, L)) -> int:
    """Template slots with a residue in the tokens (default: chain A's)."""
    restype = features["template_restype"].numpy()[:, tokens]
    return int((restype != GAP).any(axis=1).sum())


def test_top_k_features_snapshot(fixture, ndarrays_regression):
    """Validation-style top-k: the first four usable templates, in alignment order."""
    dataset = make_training_dataset(fixture, "ValidationPDBDataset")
    features = _template_features(dataset, _dimer())

    # 1abc, 2def and 5mno; 3ghi is released after the cutoff, 4jkl has no array
    assert _n_nonempty_slots(features) == 3
    restype = features["template_restype"].numpy()
    # Both copies get the same templates in the same slots
    np.testing.assert_array_equal(restype[:, :L], restype[:, L:])
    assert (restype[3] == GAP).all()
    ndarrays_regression.check(
        {name: value.numpy() for name, value in features.items()},
        default_tolerance={"atol": 0, "rtol": 0},
    )


def test_random_draw_is_shared_and_deterministic(fixture):
    dataset = make_training_dataset(fixture)
    features_1 = _template_features(dataset, _dimer(), seed=3)
    warm_features = _template_features(dataset, _dimer(), seed=3)
    fresh_features = _template_features(make_training_dataset(fixture), _dimer(), 3)

    for name in features_1:
        np.testing.assert_array_equal(features_1[name], warm_features[name])
        np.testing.assert_array_equal(features_1[name], fresh_features[name])
    # One draw per entity: both copies show the same templates in the same slots.
    # Checked over many seeds, since for some seeds draws per copy would coincide
    draws = set()
    for seed in range(40):
        features = _template_features(dataset, _dimer(), seed=seed)
        restype = features["template_restype"].numpy()
        np.testing.assert_array_equal(
            restype[:, :L], restype[:, L:], err_msg=f"seed {seed}"
        )
        draws.add(restype[:, :L].tobytes())
    # The seeds give different draws
    assert len(draws) > 1


def test_one_global_draw(fixture):
    dataset = make_training_dataset(fixture)
    _template_features(dataset, _dimer(), seed=11)
    after = np.random.get_state()[1].copy()

    np.random.seed(11)
    np.random.randint(0, 2**63 - 1, dtype=np.int64)
    np.testing.assert_array_equal(after, np.random.get_state()[1])

    # Top-k selection draws nothing
    top_k = make_training_dataset(fixture, "ValidationPDBDataset")
    _template_features(top_k, _dimer(), seed=11)
    after_top_k = np.random.get_state()[1].copy()
    np.random.seed(11)
    np.testing.assert_array_equal(after_top_k, np.random.get_state()[1])


def _align_hits_to_prefix(fixture, n_aligned):
    """Rewrites the fixture's alignment so that every hit aligns to the first
    ``n_aligned`` query residues only."""
    path = fixture.alignment_directory / "1qry_A" / "hmm_output.a3m"
    lines = path.read_text().splitlines()
    rewritten = lines[:2]
    for header, row in zip(lines[2::2], lines[3::2], strict=True):
        name, description = header.split(" ", 1)
        assert name.endswith(f"/1-{L}") and len(row) == L
        rewritten += [
            f"{name.rsplit('/', 1)[0]}/1-{n_aligned} {description}",
            row[:n_aligned] + "-" * (L - n_aligned),
        ]
    path.write_text("\n".join(rewritten) + "\n")


def test_cropped_copy_has_empty_slots(fixture):
    """A copy cropped to residues no template covers keeps the draw but gets empty
    slots; the other copy keeps its templates."""
    n_aligned = 20
    _align_hits_to_prefix(fixture, n_aligned)
    dataset = make_training_dataset(fixture, "ValidationPDBDataset")
    features = _template_features(dataset, _dimer(crop_b=range(n_aligned + 1, L + 1)))

    restype = features["template_restype"].numpy()
    assert restype.shape[1] == 2 * L - n_aligned
    assert (restype[:3, :n_aligned] != GAP).all()
    assert (restype[:, n_aligned:L] == GAP).all()
    assert (restype[:, L:] == GAP).all()


def test_raw_cif_mode_matches_arrays(fixture):
    arrays = make_training_dataset(fixture, "ValidationPDBDataset")
    cifs = make_training_dataset(fixture, "ValidationPDBDataset", mode="cif")
    assert cifs.template_structure_mode == "cif"
    features_arrays = _template_features(arrays, _dimer())
    features_cifs = _template_features(cifs, _dimer())

    # The array-less template (third usable hit) is used from its mmCIF file
    assert _n_nonempty_slots(features_cifs) == 4
    for name in features_arrays:
        np.testing.assert_array_equal(
            features_arrays[name][:2], features_cifs[name][:2], err_msg=name
        )


def test_query_release_date_cutoff(tmp_path, template_ccd_sqlite):
    """WeightedPDB: templates released up to 60 days before the query, inclusive."""
    fixture = write_training_template_fixture(
        tmp_path, template_ccd_sqlite, release_date=date(2003, 3, 2)
    )
    dataset = make_training_dataset(fixture, template={"take_top_k": True})
    # 5mno (2003-01-01) is exactly 60 days before 2003-03-02
    assert _n_nonempty_slots(_template_features(dataset, _dimer())) == 3

    fixture = write_training_template_fixture(
        tmp_path / "later", template_ccd_sqlite, release_date=date(2003, 3, 1)
    )
    dataset = make_training_dataset(fixture, template={"take_top_k": True})
    assert _n_nonempty_slots(_template_features(dataset, _dimer())) == 2


def test_query_bounds_guard(fixture):
    dataset = make_training_dataset(fixture, "ValidationPDBDataset")
    atom_array = make_query_atom_array(
        {"A": TRAINING_QUERY, "B": TRAINING_QUERY},
        res_ids={"B": range(2, L + 2)},
    )
    features = _template_features(dataset, atom_array)

    assert _n_nonempty_slots(features) == 3
    assert _n_nonempty_slots(features, slice(L, 2 * L)) == 0


def test_pickled_dataset_gives_the_features(fixture):
    dataset = make_training_dataset(fixture, "ValidationPDBDataset")
    expected = _template_features(dataset, _dimer())
    restored = pickle.loads(pickle.dumps(dataset))
    features = _template_features(restored, _dimer())
    for name in expected:
        np.testing.assert_array_equal(expected[name], features[name], err_msg=name)


def test_resources_are_checked_at_construction(fixture, tmp_path):
    (tmp_path / "bad").mkdir()
    bad_index = metadata_sqlite(
        tmp_path / "bad", [], letter_table_sha1="0" * 40, name="bad.sqlite"
    )
    with pytest.raises(TemplateMetadataVersionError):
        make_training_dataset(fixture, mode="cif", template_metadata_path=bad_index)
