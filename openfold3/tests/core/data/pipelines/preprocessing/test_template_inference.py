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

"""Tests for the template inputs of inference runs: preparation at prepare_data
(structure resolution, hit tables, validation) and template selection at getitem."""

import io
import logging
import re
from datetime import date
from pathlib import Path
from unittest.mock import patch

import biotite.structure.io.pdbx as pdbx
import numpy as np
import pandas as pd
import pytest
import requests

import openfold3
from openfold3.core.data.framework.data_module import (
    DataModuleConfig,
    InferenceDataModule,
)
from openfold3.core.data.framework.single_datasets.inference import InferenceDataset
from openfold3.core.data.io.sequence.template_alignment import (
    AlignmentReaderSettings,
    AlignmentSource,
    open_alignment_reader,
)
from openfold3.core.data.io.structure.ccd_sqlite import SQLiteCCD
from openfold3.core.data.pipelines.preprocessing import template_inference as ti
from openfold3.core.data.pipelines.preprocessing.template import (
    TemplatePreprocessorSettings,
)
from openfold3.core.data.pipelines.preprocessing.template_inference import (
    build_cif_direct_candidates,
    kalign_hit_row,
    m8_override_key,
    prepare_inference_template_inputs,
)
from openfold3.core.data.pipelines.sample_processing.template_candidates import (
    ChainTemplateInput,
    LRUMemo,
)
from openfold3.core.data.primitives.sequence.template_hit_filter import (
    parse_hit_description,
    query_to_hit_mapping,
)
from openfold3.core.data.resources.residues import RESTYPE_INDEX_3
from openfold3.core.data.tools.colabfold_msa_server import MsaComputationSettings
from openfold3.projects.of3_all_atom.config.dataset_config_components import (
    InferenceTemplateSettings,
)
from openfold3.projects.of3_all_atom.config.dataset_configs import (
    InferenceDatasetSpec,
    InferenceJobConfig,
)
from openfold3.projects.of3_all_atom.config.inference_query_format import (
    InferenceQuerySet,
    TemplateAlignmentOrigin,
)
from openfold3.tests.utils.template_helpers import (
    TRAINING_QUERY,
    make_metadata,
    make_query_atom_array,
    metadata_index,
    template_metadata_for,
    write_template_alignment,
    write_training_template_fixture,
)

GAP = RESTYPE_INDEX_3["GAP"]
MMCIFS = Path(openfold3.__file__).parent / "tests" / "test_data" / "mmcifs"
#: Chain A of 1kd8, and how far a copy of it is moved to tell the two apart
KD8_CHAIN_A = "EVKQLEAEVEEIESEVWHLENEVARLEKENAECEA"
SHIFT = 5.0
# InferenceJobConfig.template is typed as the inference subclass, so a plain
# TemplateSettings instance is rejected even when its values are the same
TEMPLATE = InferenceTemplateSettings(
    take_top_k=True, max_release_date=date(2021, 9, 30)
)


@pytest.fixture
def template_dataset(tmp_path, template_ccd_sqlite):
    """Templates 1abc, 2def, 3ghi (2025), 4jkl (no array), 5mno of TRAINING_QUERY."""
    return write_training_template_fixture(
        tmp_path / "template_dataset", template_ccd_sqlite
    )


def _query_set(path=None, **chain_fields) -> InferenceQuerySet:
    chain = {
        "molecule_type": "protein",
        "chain_ids": ["A", "B"],
        "sequence": TRAINING_QUERY,
        **chain_fields,
    }
    if path is not None:
        chain["template_alignment_file_path"] = str(path)
    return InferenceQuerySet.model_validate(
        {"queries": {"q": {"query_name": "q", "chains": [chain]}}}
    )


def _tps(tmp_path, **fields) -> TemplatePreprocessorSettings:
    fields.setdefault("fetch_missing_structures", False)
    return TemplatePreprocessorSettings(output_directory=tmp_path / "out", **fields)


def _dataset(query_set, tps, ccd_path, use_templates=True):
    return InferenceDataset(
        InferenceJobConfig(
            query_set=query_set,
            template=TEMPLATE,
            template_preprocessor_settings=tps,
            ccd_file_path=ccd_path,
            use_templates=use_templates,
        )
    )


def _getitem(query_set, tps, ccd_path, use_templates=True):
    dataset = _dataset(query_set, tps, ccd_path, use_templates)
    query = query_set.queries["q"]
    atom_array = make_query_atom_array({"A": TRAINING_QUERY, "B": TRAINING_QUERY})
    features = dataset.create_template_features(
        query, atom_array, len(np.unique(atom_array.token_id))
    )
    return dataset, features


def _candidates(dataset, query_set, name="q"):
    provider = dataset.template_candidate_provider
    chain = query_set.queries[name].chains[0]
    chain_input = ti.chain_template_input(chain, dataset.template_preprocessor_settings)
    result = provider.get_candidate_result(chain_input, date(2021, 9, 30), 4)
    return [c.template_id for c in result.candidates]


def _alignment(
    template_dataset, tmp_path, pdb_ids=("1abc", "2def", "3ghi", "4jkl", "5mno")
):
    return write_template_alignment(
        tmp_path / "aln" / "hmm_output.a3m",
        TRAINING_QUERY,
        [template_dataset.records[(p, "A")] for p in pdb_ids],
    )


# ---------------------------------------------------------------------------
# Hit table rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "template",
    ["XXMKTAYIAKQRGSLEV", "MKTAYIAKWWWQRGSLEVFH"],
    ids=["n_overhang", "insert"],
)
def test_kalign_hit_row_roundtrip(tmp_path, template):
    query = "MKTAYIAKQRGSLEVFH"
    record = make_metadata("1abc", "B", "C", template)
    row = kalign_hit_row(query, record)
    assert row is not None
    name, description, aligned = row

    hit = parse_hit_description(name, description)
    assert (hit.pdb_id, hit.auth_chain_id, hit.full_length) == (
        "1abc",
        "B",
        len(template),
    )
    # One match column per query residue; the row's residues are a stretch of the
    # template
    assert sum(c.isupper() or c == "-" for c in aligned.decode()) == len(query)
    residues = aligned.decode().upper().replace("-", "")
    assert residues == template[hit.start - 1 : hit.end]

    path = tmp_path / "x.a3m"
    ti.write_alignment_a3m(path, query, [row])
    with open_alignment_reader(
        AlignmentSource.from_file(path), settings=AlignmentReaderSettings()
    ) as reader:
        assert reader.query.sequence == query
        (read_row,) = reader.read(10)
    pairs = query_to_hit_mapping(read_row.aligned, hit, template.encode())
    assert len(pairs) > 0
    assert np.all(np.diff(pairs, axis=0) > 0)


def test_peptides_of_nucleotide_letters_are_aligned_as_protein():
    """Peptides of only A, C, G and T are aligned with protein scoring, not as DNA,
    in hit table conversion and for template structures given directly."""
    query = "GCATGCAGTCAGTCAAGCTTGCA"
    template = "GCATGCAGTTCAGTCAAGCTGCA"
    row = kalign_hit_row(query, make_metadata("1abc", "A", "A", template))
    # As DNA, query residue 9 (T) would pair with template residue 9
    assert row[2] == b"GCATGCAGtTCAGTCAAGC-TGCA"

    with patch.object(
        ti,
        "_chain_residues",
        lambda chain, letters: (template, np.arange(1, len(template) + 1)),
    ):
        _, idx_map = ti._align_cif_chain(query, None, {})
    assert idx_map[8].tolist() == [9, 10]


# ---------------------------------------------------------------------------
# Precomputed alignments
# ---------------------------------------------------------------------------


def test_global_index_needs_no_preparation(template_dataset, tmp_path):
    """With the global index and its arrays and nothing to resolve, getitem does the
    whole selection: date and structure checks apply, nothing is written."""
    query_set = _query_set(_alignment(template_dataset, tmp_path))
    tps = _tps(
        tmp_path,
        metadata_path=template_dataset.metadata_path,
        structure_array_directory=template_dataset.structure_array_directory,
    )
    prepare_inference_template_inputs(query_set, TEMPLATE, tps)
    assert tps.run_metadata_path is None
    assert tps.run_alignment_paths == {}

    dataset, features = _getitem(query_set, tps, template_dataset.ccd_path)

    assert _candidates(dataset, query_set) == ["1abc_A", "2def_A", "5mno_A"]
    restype = features["template_restype"].numpy()
    np.testing.assert_array_equal(restype[:, :30], restype[:, 30:])
    assert (restype[:3] != GAP).any(axis=1).all() and (restype[3] == GAP).all()


def test_local_mmcifs_without_index(template_dataset, tmp_path):
    """Without an index, the hits' entries are parsed from the user's mmCIF
    directory into a run-local index and structure arrays; the user directory is
    not written to and the query set is not changed."""
    alignment = _alignment(template_dataset, tmp_path)
    query_set = _query_set(alignment)
    before = query_set.model_dump_json()
    mirror = sorted(p.name for p in template_dataset.mmcif_directory.iterdir())
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)

    prepare_inference_template_inputs(query_set, TEMPLATE, tps)

    assert query_set.model_dump_json() == before
    assert sorted(p.name for p in template_dataset.mmcif_directory.iterdir()) == mirror
    assert tps.run_metadata_path == tps.output_directory / "template_metadata.sqlite"
    run_arrays = tps.run_structure_array_directory
    assert (run_arrays / "1abc" / "1abc_A.npz").is_file()
    # A hit without a record is resolved for its release date, even if it then
    # fails the date check (3ghi, 2025)
    assert (run_arrays / "3ghi" / "3ghi_A.npz").is_file()

    dataset, features = _getitem(query_set, tps, template_dataset.ccd_path)
    # The array-less entry is usable from its mmCIF file at inference
    assert _candidates(dataset, query_set) == ["1abc_A", "2def_A", "4jkl_A", "5mno_A"]
    assert (features["template_restype"].numpy() != GAP).any(axis=1).all()


def test_budget_stops_preparation_as_a_prefix(template_dataset, tmp_path):
    query_set = _query_set(_alignment(template_dataset, tmp_path))
    tps = _tps(
        tmp_path,
        structure_directory=template_dataset.mmcif_directory,
        max_prepare_resolves=1,
    )
    prepare_inference_template_inputs(query_set, TEMPLATE, tps)

    dataset, _ = _getitem(query_set, tps, template_dataset.ccd_path)
    # Only the first entry was resolved; later hits have no metadata at getitem
    assert _candidates(dataset, query_set) == ["1abc_A"]


def test_query_row_mismatch_gives_no_templates(template_dataset, tmp_path, caplog):
    alignment = _alignment(template_dataset, tmp_path)
    query_set = _query_set(alignment, sequence=TRAINING_QUERY[:-1] + "A")
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)
    with caplog.at_level(logging.WARNING, logger=ti.logger.name):
        prepare_inference_template_inputs(query_set, TEMPLATE, tps)
    assert any("not computed for this query" in r.getMessage() for r in caplog.records)

    _, features = _getitem(query_set, tps, template_dataset.ccd_path)
    assert (features["template_restype"].numpy() == GAP).all()


def test_empty_alignment_means_no_hits(template_dataset, tmp_path, caplog):
    empty = tmp_path / "empty" / "hmm_output.sto"
    empty.parent.mkdir()
    empty.touch()
    query_set = _query_set(empty)
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)

    with caplog.at_level(logging.WARNING):
        prepare_inference_template_inputs(query_set, TEMPLATE, tps)
        _, features = _getitem(query_set, tps, template_dataset.ccd_path)

    assert (features["template_restype"].numpy() == GAP).all()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def _a3m_to_sto(a3m: Path) -> Path:
    """An alignment without insertions in Stockholm form, as hmmalign writes it."""
    lines = a3m.read_text().splitlines()
    names, _, descriptions = zip(
        *(header[1:].partition(" ") for header in lines[::2]), strict=True
    )
    rows = lines[1::2]
    assert not any(c.islower() for row in rows for c in row)
    n = len(rows[0])
    text = ["# STOCKHOLM 1.0", ""]
    text += [
        f"#=GS {name} DE {description or f'mol:protein length:{n}'}"
        for name, description in zip(names, descriptions, strict=True)
    ]
    text += ["", *(f"{name} {row}" for name, row in zip(names, rows, strict=True))]
    text += [f"#=GC RF {'x' * n}", "//"]
    sto = a3m.with_suffix(".sto")
    sto.write_text("\n".join(text) + "\n")
    return sto


def _template_input(form: str, template_dataset, tmp_path: Path) -> dict:
    """The chain fields that give templates of TRAINING_QUERY in one of the forms a
    query can hold."""
    directory = tmp_path / "template_input"
    directory.mkdir(exist_ok=True)
    cif_paths = [
        str(template_dataset.mmcif_directory / f"{p}.cif") for p in ("1abc", "2def")
    ]
    match form:
        case "sto" | "a3m":
            path = write_template_alignment(
                directory / "hmm_output.a3m",
                TRAINING_QUERY,
                [template_dataset.records[(p, "A")] for p in ("1abc", "2def")],
            )
            if form == "sto":
                path = _a3m_to_sto(path)
        case "m8":
            path = _m8(directory / "hits.m8", ["1abc_A", "2def_A"])
        case "npz":
            # As a query set logged by an earlier version holds it
            path = directory / "cache_entry.npz"
            np.savez(path, idx_map=np.zeros(1))
            return {
                "template_alignment_file_path": str(path),
                "template_entry_chain_ids": ["1abc_A", "2def_A"],
            }
        case "cif":
            return {"template_cif_paths": cif_paths}
        case "cif_with_chain_ids":
            return {
                "template_cif_paths": cif_paths,
                "template_cif_chain_ids": ["A", "A"],
            }
    return {"template_alignment_file_path": str(path)}


def _run_template_features(
    template_dataset, tmp_path, *, use_templates, **chain_fields
):
    """Template preprocessor settings and template features of a query after the data
    module of a run has prepared it (prepare_data, setup and getitem)."""
    tps = _tps(
        tmp_path,
        metadata_path=template_dataset.metadata_path,
        structure_array_directory=template_dataset.structure_array_directory,
    )
    job = InferenceJobConfig(
        query_set=_query_set(**chain_fields),
        template=TEMPLATE,
        template_preprocessor_settings=tps,
        ccd_file_path=template_dataset.ccd_path,
        use_templates=use_templates,
    )
    data_module = InferenceDataModule(
        DataModuleConfig(
            datasets=[InferenceDatasetSpec(config=job)],
            batch_size=1,
            epoch_len=1,
            num_epochs=1,
        ),
        use_msa_server=False,
        use_templates=use_templates,
        msa_computation_settings=MsaComputationSettings(
            msa_output_directory=tmp_path / "msas"
        ),
    )
    data_module.prepare_data()
    data_module.setup()
    batch = next(iter(data_module.predict_dataloader()))
    features = {k: v for k, v in batch.items() if k.startswith("template_")}
    return data_module.inference_config.template_preprocessor_settings, features


@pytest.mark.filterwarnings("ignore:'template_entry_chain_ids' is ignored")
@pytest.mark.parametrize(
    "form", ["sto", "a3m", "m8", "npz", "cif", "cif_with_chain_ids"]
)
def test_use_templates_false_ignores_every_template_input(
    template_dataset, tmp_path, form
):
    """With use_templates off, a query gets the features it has without its template
    input, in whatever form that is given.

    Regression test for #534: a preprocessed template cache entry (.npz), which a
    logged query set held, was featurized with use_templates off, while alignments
    and CIF files were not.
    """
    fields = _template_input(form, template_dataset, tmp_path)

    tps, features = _run_template_features(
        template_dataset, tmp_path, use_templates=False, **fields
    )
    _, without_input = _run_template_features(
        template_dataset, tmp_path, use_templates=False
    )

    assert features.keys() == without_input.keys()
    for name, value in features.items():
        np.testing.assert_array_equal(value, without_input[name], err_msg=name)
    assert (features["template_restype"].numpy() == GAP).all()
    # Nothing was prepared either
    assert tps.run_alignment_paths == {} and tps.run_metadata_path is None

    # The same input is not ignored with use_templates on
    if form == "npz":
        with pytest.raises(ValueError, match="no longer supported"):
            _run_template_features(
                template_dataset, tmp_path, use_templates=True, **fields
            )
    else:
        _, used = _run_template_features(
            template_dataset, tmp_path, use_templates=True, **fields
        )
        assert (used["template_restype"].numpy() != GAP).any()


def test_timed_out_preparation_does_not_fail_the_run(
    template_dataset, tmp_path, caplog
):
    """A job stopped by its timeout is logged; the run goes on without what it would
    have found."""

    def timed_out(timeout, func, args=(), kwargs=None):
        raise ti.FunctionTimedOut("", timeout, func, args, kwargs)

    query_set = _query_set(_alignment(template_dataset, tmp_path))
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)
    with (
        patch.object(ti, "func_timeout", timed_out),
        caplog.at_level(logging.WARNING, logger=ti.logger.name),
    ):
        prepare_inference_template_inputs(query_set, TEMPLATE, tps)
    assert any(
        f"stopped after {tps.preprocess_timeout} s" in r.getMessage()
        for r in caplog.records
    )

    dataset, features = _getitem(query_set, tps, template_dataset.ccd_path)
    assert _candidates(dataset, query_set) == []
    assert (features["template_restype"].numpy() == GAP).all()


# ---------------------------------------------------------------------------
# Hit tables
# ---------------------------------------------------------------------------


def _m8(path: Path, template_ids) -> Path:
    n = len(template_ids)
    pd.DataFrame(
        {
            0: [101] * n,
            1: list(template_ids),
            **{i: [1] * n for i in range(2, 10)},
            10: [1e-10 * (i + 1) for i in range(n)],
            11: [100] * n,
        }
    ).to_csv(path, sep="\t", header=False, index=False)
    return path


#: 7VDO: one entity of four chains whose label and author chain IDs are ordered
#: differently, label -> author A -> D, B -> A, C -> B, D -> C (RCSB's per-chain
#: records). Every author chain ID is also another chain's label chain ID, so reading
#: a hit's chain ID as the wrong kind finds a chain, just not the hit's. The
#: sequences are made distinct here to tell the chains apart.
VDO_LABEL_TO_AUTHOR = {"A": "D", "B": "A", "C": "B", "D": "C"}
VDO_SEQUENCES = {
    "A": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVK",
    "B": "GSHMSLFDKLVSAAGEELRRQGVPVSIEELEAAAEGRPLPIIRVAPLREAWERLGEDV",
    "C": "MDELLKQAIEEAKRRGDTPVVVHLEGLDKSRAEELARRLAEEGFRVVVIRPDDPELAK",
    "D": "SNAMTQYRLLVIDDDPTLRELLARVLEREGYEVLTAENGEEALRLLREHRPDLVLLDI",
}


@pytest.mark.parametrize("author", sorted(VDO_LABEL_TO_AUTHOR.values()))
def test_m8_hits_are_read_by_author_chain(tmp_path, author):
    """An m8 hit names its chain by author chain ID, as ColabFold writes it, and the
    metadata index maps it to its label chain, whose structure is used.

    Replaces the RCSB lookup that paired an entity's sorted label and author chain
    IDs by position, which gave 7VDO the identity: a hit on author chain B was taken
    from label chain B, which is author chain A.
    """
    label = {a: lbl for lbl, a in VDO_LABEL_TO_AUTHOR.items()}[author]
    index = metadata_index(
        make_metadata("7vdo", a, lbl, VDO_SEQUENCES[lbl])
        for lbl, a in VDO_LABEL_TO_AUTHOR.items()
    )
    query = VDO_SEQUENCES[label]

    reader = ti.M8HitRowReader(
        _m8(tmp_path / "hits.m8", [f"7vdo_{author}"]), query, index, index
    )
    (row,) = reader.read(1)

    assert row.name == f"7vdo_{author}/1-{len(query)}"
    # The row is built from the sequence of the hit's own chain: the query's
    assert row.aligned == query.encode()


FDL_DIR = (
    Path(openfold3.__file__).parent
    / "tests"
    / "test_data"
    / "template_preprocessing"
    / "1fdl"
)


@pytest.mark.parametrize(
    "rep_id, hits",
    [
        # Light and heavy chain: author L and H are label A and B
        ("1fdl_A", ["1fdl_L", "1qbl_L", "1jhk_L"]),
        ("1fdl_B", ["1fdl_H", "1qbl_H", "3hfm_H"]),
    ],
)
def test_colabfold_hit_tables_find_their_chains(
    template_metadata_fixture, tmp_path, rep_id, hits
):
    """ColabFold's hit tables, which name author chains, find every hit in the
    metadata index built from the deposited mmCIFs. Read by label chain ID, none of
    these was found (1fdl has no label chain L or H)."""
    fasta = (FDL_DIR / "representatives.fasta").read_text().split(">")[1:]
    query = dict(entry.split("\n", 1) for entry in fasta)[rep_id].replace("\n", "")
    m8 = FDL_DIR / "template_alignments" / rep_id / "colabfold_template.m8"
    query_set = _query_set(m8, sequence=query)
    tps = _tps(
        tmp_path,
        metadata_path=template_metadata_fixture.metadata_path,
        structure_array_directory=template_metadata_fixture.structure_array_directory,
    )

    prepare_inference_template_inputs(query_set, TEMPLATE, tps)

    converted = Path(tps.run_alignment_paths[m8_override_key(m8, query)])
    headers = converted.read_text().splitlines()[::2]
    assert [h[1:].split("/")[0] for h in headers[1:]] == hits


def _converted_hits(tps, m8, query) -> list[str]:
    """The ``<pdb>_<chain>`` of each hit row of an m8 table's converted alignment."""
    converted = Path(tps.run_alignment_paths[m8_override_key(m8, query)])
    headers = converted.read_text().splitlines()[::2]
    return [h[1:].split("/")[0] for h in headers[1:]]


def _fdl_light_chain() -> tuple[str, pd.DataFrame]:
    """1fdl's light chain sequence and its ColabFold hit table."""
    fasta = (FDL_DIR / "representatives.fasta").read_text().split(">")[1:]
    query = dict(entry.split("\n", 1) for entry in fasta)["1fdl_A"].replace("\n", "")
    table = pd.read_csv(
        FDL_DIR / "template_alignments" / "1fdl_A" / "colabfold_template.m8",
        sep="\t",
        header=None,
    )
    return query, table


#: 1RNB (ribonuclease T1 with d(GpC)): the protein is author chain A, label chain B;
#: label chain A is the DNA, author chain C
RNB_PROTEIN = (
    "AQVINTFDGVADYLQTYHKLPNDYITKSEAQALGWVASKGNLADVAPGKSIGGDIFSNREGKLPGKSGRTWREADINYTS"
    "GFRNSDRILYSSDWLIYKTTDHYQTFTKIR"
)


def test_m8_hit_on_a_relabelled_chain_uses_its_label_chain(tmp_path):
    """A hit on author chain A of 1RNB is taken from label chain B, the protein.

    Read as a label chain ID, A is the DNA chain, which has no template record, so
    the hit was lost (the old client mapped author A to label B through RCSB first).
    """
    mmcifs = tmp_path / "mmcifs"
    mmcifs.mkdir()
    (mmcifs / "1rnb.cif").write_bytes((MMCIFS / "1rnb.cif").read_bytes())
    m8 = _m8(tmp_path / "hits.m8", ["1rnb_A"])
    query_set = _query_set(m8, sequence=RNB_PROTEIN)
    tps = _tps(tmp_path, structure_directory=mmcifs)

    prepare_inference_template_inputs(
        query_set, TEMPLATE.model_copy(update={"max_release_date": None}), tps
    )

    converted = Path(tps.run_alignment_paths[m8_override_key(m8, RNB_PROTEIN)])
    lines = converted.read_text().splitlines()
    assert lines[2].split("/")[0] == ">1rnb_A"
    # The row is built from the protein chain's own sequence: the query's
    assert lines[3] == RNB_PROTEIN


def test_m8_hit_on_a_missing_chain_is_skipped(template_metadata_fixture, tmp_path):
    """A hit on a chain its entry does not have is skipped; the others are used."""
    query, table = _fdl_light_chain()
    unknown = table.iloc[[0]].copy()
    unknown[1] = "1fdl_Z"
    table = pd.concat([table.iloc[:1], unknown, table.iloc[1:]], ignore_index=True)
    m8 = tmp_path / "hits.m8"
    table.to_csv(m8, sep="\t", header=False, index=False)
    tps = _tps(
        tmp_path,
        metadata_path=template_metadata_fixture.metadata_path,
        structure_array_directory=template_metadata_fixture.structure_array_directory,
    )

    prepare_inference_template_inputs(_query_set(m8, sequence=query), TEMPLATE, tps)

    assert _converted_hits(tps, m8, query) == ["1fdl_L", "1qbl_L", "1jhk_L"]


def test_m8_hit_on_an_obsolete_entry_is_skipped(template_metadata_fixture, tmp_path):
    """A hit on an entry that cannot be downloaded (an obsolete PDB ID, #170) is
    skipped without failing the run; the others are used."""
    query, table = _fdl_light_chain()
    obsolete = table.iloc[[0]].copy()
    obsolete[1] = "7qe7_A"
    table = pd.concat([obsolete, table], ignore_index=True)
    m8 = tmp_path / "hits.m8"
    table.to_csv(m8, sep="\t", header=False, index=False)
    urls = []

    def get(self, url, **kwargs):
        urls.append(url)
        response = requests.Response()
        response.status_code = 404
        response.url = url
        return response

    tps = _tps(
        tmp_path,
        metadata_path=template_metadata_fixture.metadata_path,
        structure_array_directory=template_metadata_fixture.structure_array_directory,
        fetch_missing_structures=True,
    )
    # Without a cutoff, an entry absent from the index is looked for
    with patch.object(requests.Session, "get", get):
        prepare_inference_template_inputs(
            _query_set(m8, sequence=query),
            TEMPLATE.model_copy(update={"max_release_date": None}),
            tps,
        )

    assert urls and all("7qe7" in url.lower() for url in urls)
    assert _converted_hits(tps, m8, query) == ["1fdl_L", "1qbl_L", "1jhk_L"]


# ColabFold hit tables saved by earlier versions name label chain IDs


#: Label chain IDs of the 1fdl fixture's light (L) and heavy (H) chain hits
FDL_AUTHOR_TO_LABEL = {"L": "A", "H": "B"}


def _fdl_query(rep_id: str) -> str:
    fasta = (FDL_DIR / "representatives.fasta").read_text().split(">")[1:]
    return dict(entry.split("\n", 1) for entry in fasta)[rep_id].replace("\n", "")


def _old_fdl_table(tmp_path: Path, rep_id: str) -> Path:
    """The hit table of a 1fdl chain as earlier versions saved it."""
    new = FDL_DIR / "template_alignments" / rep_id / "colabfold_template.m8"
    table = pd.read_csv(new, sep="\t", header=None, dtype=str)
    table[1] = [
        f"{pdb_id}_{FDL_AUTHOR_TO_LABEL.get(author, author)}"
        for pdb_id, author in table[1].str.split("_")
    ]
    path = tmp_path / rep_id / "colabfold_template.m8"
    path.parent.mkdir()
    table.to_csv(path, sep="\t", header=False, index=False)
    return path


def _fdl_tps(tmp_path, fixture) -> TemplatePreprocessorSettings:
    return _tps(
        tmp_path,
        metadata_path=fixture.metadata_path,
        structure_array_directory=fixture.structure_array_directory,
    )


def test_label_named_hit_tables_stop_the_run(template_metadata_fixture, tmp_path):
    """Hit tables that name label chain IDs are an error, which names each of them."""
    paths = {
        rep_id: _old_fdl_table(tmp_path, rep_id) for rep_id in ("1fdl_A", "1fdl_B")
    }
    query_set = InferenceQuerySet.model_validate(
        {
            "queries": {
                rep_id: {
                    "query_name": rep_id,
                    "chains": [
                        {
                            "molecule_type": "protein",
                            "chain_ids": ["A"],
                            "sequence": _fdl_query(rep_id),
                            "template_alignment_file_path": str(path),
                        }
                    ],
                }
                for rep_id, path in paths.items()
            }
        }
    )
    tps = _fdl_tps(tmp_path, template_metadata_fixture)

    with pytest.raises(ValueError, match="label chain IDs") as error:
        prepare_inference_template_inputs(query_set, TEMPLATE, tps)

    message = str(error.value)
    assert all(str(path) in message for path in paths.values())
    assert "1fdl_A is author chain L" in message
    assert "1fdl_B is author chain H" in message


def test_old_hit_table_with_equal_chain_ids_is_used(
    template_metadata_fixture, tmp_path
):
    """Where the label and author chain IDs of every hit are the same (the lysozyme
    hits), an old hit table reads the same as a new one."""
    m8 = _old_fdl_table(tmp_path, "1fdl_C")
    query = _fdl_query("1fdl_C")
    tps = _fdl_tps(tmp_path, template_metadata_fixture)

    prepare_inference_template_inputs(_query_set(m8, sequence=query), TEMPLATE, tps)

    assert tps.run_alignment_paths[m8_override_key(m8, query)] is not None


#: An entry of two proteins whose label and author chain IDs are swapped
SWAPPED = [
    make_metadata("1swp", "B", "A", VDO_SEQUENCES["A"], entity_id=1),
    make_metadata("1swp", "A", "B", VDO_SEQUENCES["B"], entity_id=2),
]


def _read_table(path: Path, rows, query: str, records) -> ti.M8HitRowReader:
    """A reader of ``rows`` after it has read all of them."""
    path.write_text("".join("\t".join(map(str, row)) + "\n" for row in rows))
    index = metadata_index(records)
    reader = ti.M8HitRowReader(path, query, index, index)
    while reader.read(1):
        pass
    return reader


def _hit(template_id, identity, length, *cigar, gaps=0):
    span = (1, length, 1, length)
    return (101, template_id, identity, length, 0, gaps, *span, 1e-9, 100, *cigar)


@pytest.mark.parametrize(
    "identity, cigar",
    [("1.000", True), ("1.000", False), ("100.0", False)],
    ids=["colabfold", "no_cigar", "percent"],
)
def test_swapped_chain_ids_are_told_apart_by_identity(tmp_path, identity, cigar):
    """Both chain IDs of a hit exist and belong to different proteins: the identity
    the row states fits only the chain it was computed for."""
    # The query is label chain A, author chain B
    query = VDO_SEQUENCES["A"]
    n = len(query)
    columns = (f"{n}M",) if cigar else ()

    def read(template_id):
        rows = [_hit(template_id, identity, n, *columns)]
        return _read_table(tmp_path / "hits.m8", rows, query, SWAPPED)

    assert read("1swp_B").label_named_hit() is None
    assert read("1swp_A").label_named_hit() == ("1swp_A", "B")


def test_gapped_identity_follows_the_cigar(tmp_path):
    """Insertions are query residues and deletions template residues, as in
    ColabFold's tables."""
    template = VDO_SEQUENCES["A"]
    query = template[:20] + "GGG" + template[20:40] + template[45:]
    n_columns = len(template) + 3
    identity = (len(template) - 5) / n_columns
    spans = (1, len(query), 1, len(template))
    cigar = f"20M3I20M5D{len(template) - 45}M"
    row = (identity, n_columns, 0, 2, *spans, 1e-9, 100, cigar)

    def read(template_id):
        rows = [(101, template_id, *row)]
        return _read_table(tmp_path / "hits.m8", rows, query, SWAPPED)

    assert read("1swp_B").label_named_hit() is None
    assert read("1swp_A").label_named_hit() == ("1swp_A", "B")


def test_gapped_hits_without_cigar_are_checked_by_name(tmp_path):
    """Without the alignment the identity cannot be checked: a hit tells the two kinds
    of chain ID apart only if its chain ID exists as one of them."""
    query = VDO_SEQUENCES["A"]
    renamed = [make_metadata("1ren", "H", "A", query)]

    def read(template_id, records):
        rows = [_hit(template_id, "1.000", len(query), gaps=1)]
        return _read_table(tmp_path / "hits.m8", rows, query, records)

    assert read("1ren_A", renamed).label_named_hit() == ("1ren_A", "H")
    assert read("1ren_H", renamed).label_named_hit() is None
    # Known limit: both chain IDs exist
    assert read("1swp_A", SWAPPED).label_named_hit() is None


def test_one_unmatched_hit_does_not_condemn_a_table(tmp_path):
    """The hits decide together: an author chain ID missing from one entry (e.g.
    renamed since the search) does not make a table an old one."""
    query = VDO_SEQUENCES["A"]
    n = len(query)
    records = [*SWAPPED, make_metadata("1ren", "H", "A", query)]
    rows = [_hit(hit, "1.000", n, f"{n}M") for hit in ("1ren_A", "1swp_B")]
    reader = _read_table(tmp_path / "hits.m8", rows, query, records)
    assert reader.label_named_hit() is None


@pytest.mark.parametrize("chain_id", sorted(VDO_LABEL_TO_AUTHOR))
def test_chains_of_equal_sequence_are_not_told_apart(tmp_path, chain_id):
    """Known limit: the chains of 7VDO have one sequence, so nothing in a hit tells
    which kind of chain ID it names; the author chain is used."""
    query = VDO_SEQUENCES["A"]
    n = len(query)
    records = [
        make_metadata("7vdo", author, label, query)
        for label, author in VDO_LABEL_TO_AUTHOR.items()
    ]
    rows = [_hit(f"7vdo_{chain_id}", "1.000", n, f"{n}M")]
    reader = _read_table(tmp_path / "hits.m8", rows, query, records)

    assert reader.label_named_hit() is None
    assert reader.built_rows[0][0] == f"7vdo_{chain_id}/1-{n}"


def test_m8_conversion(template_dataset, tmp_path):
    m8 = _m8(tmp_path / "hits.m8", ["1abc_A", "9zzz_A", "2def_A", "1abc_A", "5mno_A"])
    query_set = _query_set(m8)
    before = query_set.model_dump_json()
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)

    prepare_inference_template_inputs(query_set, TEMPLATE, tps)

    assert query_set.model_dump_json() == before
    converted = Path(tps.run_alignment_paths[m8_override_key(m8, TRAINING_QUERY)])
    assert converted.parent == tps.output_directory / "template_alignments"
    text = converted.read_text().splitlines()
    assert text[:2] == [">query", TRAINING_QUERY]
    assert [line.split("/")[0] for line in text[2::2]] == [
        ">1abc_A",
        ">2def_A",
        ">1abc_A",
        ">5mno_A",
    ]

    dataset, _ = _getitem(query_set, tps, template_dataset.ccd_path)
    # The repeated hit is a duplicate; slots keep their order
    assert _candidates(dataset, query_set) == ["1abc_A", "2def_A", "5mno_A"]


def test_budget_counts_structures_not_lookups(template_dataset, tmp_path):
    """A hit of an entry resolved before (1abc has no chain Z) uses no budget."""
    query_set = _query_set(_m8(tmp_path / "hits.m8", ["1abc_A", "1abc_Z", "2def_A"]))
    tps = _tps(
        tmp_path,
        structure_directory=template_dataset.mmcif_directory,
        max_prepare_resolves=2,
    )
    prepare_inference_template_inputs(query_set, TEMPLATE, tps)

    dataset, _ = _getitem(query_set, tps, template_dataset.ccd_path)
    assert _candidates(dataset, query_set) == ["1abc_A", "2def_A"]


def test_m8_of_several_queries_is_rejected(tmp_path):
    m8 = _m8(tmp_path / "pdb70.m8", ["1abc_A", "2def_A"])
    m8.write_text(m8.read_text().replace("101", "102", 1))
    with pytest.raises(ValueError, match="holds the hits of 2 queries"):
        prepare_inference_template_inputs(
            _query_set(m8), TEMPLATE, _tps(tmp_path, fetch_missing_structures=True)
        )


def test_m8_tables_of_other_queries_do_not_collide(template_dataset, tmp_path):
    """Two queries with the same chain and sequence and different hit tables of the
    same file name get distinct converted alignments, each read by its own query."""
    (tmp_path / "q1").mkdir()
    (tmp_path / "q2").mkdir()
    paths = {
        "q1": _m8(tmp_path / "q1" / "pdb70.m8", ["1abc_A", "2def_A"]),
        "q2": _m8(tmp_path / "q2" / "pdb70.m8", ["5mno_A"]),
    }
    query_set = InferenceQuerySet.model_validate(
        {
            "queries": {
                name: {
                    "query_name": name,
                    "chains": [
                        {
                            "molecule_type": "protein",
                            "chain_ids": ["A"],
                            "sequence": TRAINING_QUERY,
                            "template_alignment_file_path": str(path),
                        }
                    ],
                }
                for name, path in paths.items()
            }
        }
    )
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)

    prepare_inference_template_inputs(query_set, TEMPLATE, tps)

    converted = {
        name: Path(tps.run_alignment_paths[m8_override_key(path, TRAINING_QUERY)])
        for name, path in paths.items()
    }
    assert converted["q1"] != converted["q2"]
    assert all(path.is_file() for path in converted.values())
    dataset = _dataset(query_set, tps, template_dataset.ccd_path)
    assert _candidates(dataset, query_set, "q1") == ["1abc_A", "2def_A"]
    assert _candidates(dataset, query_set, "q2") == ["5mno_A"]


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------


def test_skip_rule_and_downloads(template_dataset, tmp_path):
    """A hit absent from the global index is not downloaded when the cutoff is on
    or before the index snapshot; without a cutoff it is."""
    records = [template_dataset.records[("1abc", "A")]]
    index = template_metadata_for(
        tmp_path,
        records,
        SQLiteCCD(template_dataset.ccd_path),
        snapshot_date=date(2026, 10, 24),
    )
    alignment = _alignment(template_dataset, tmp_path, ("1abc", "2def"))
    calls = []
    cif_text = (template_dataset.mmcif_directory / "2def.cif").read_text()

    def fetch(pdb_id, file_format):
        calls.append((pdb_id, file_format))
        return io.StringIO(cif_text)

    def prepare(template, name):
        tps = _tps(
            tmp_path / name,
            metadata_path=index,
            structure_array_directory=template_dataset.structure_array_directory,
            fetch_missing_structures=True,
        )
        prepare_inference_template_inputs(_query_set(alignment), template, tps)
        return tps

    with patch.object(ti.rcsb, "fetch", fetch):
        prepare(TEMPLATE, "cutoff")
        assert calls == []

        tps = prepare(
            TEMPLATE.model_copy(update={"max_release_date": None}), "no_cutoff"
        )
    assert calls == [("2def", "cif")]
    assert (tps.run_structure_directory / "2def.cif").read_text() == cif_text


@pytest.mark.parametrize("status, memoized", [(404, True), (429, False)])
def test_download_http_errors(tmp_path, caplog, status, memoized):
    """A 404 (an invalid ID) is memoized without a warning; other HTTP errors are
    logged and tried again."""
    urls = []

    def get(self, url, **kwargs):
        urls.append(url)
        response = requests.Response()
        response.status_code = status
        response.url = url
        return response

    tps = _tps(tmp_path, fetch_missing_structures=True)
    tps.run_structure_directory = tmp_path
    resolver = ti.TemplateStructureResolver(tps, ccd=None, letters=None)
    ctx = ti._JobCtx(write=None)
    with (
        patch.object(requests.Session, "get", get),
        caplog.at_level(logging.WARNING, logger=ti.logger.name),
    ):
        for _ in range(2):
            assert resolver.ensure_entry("9zzz", ctx) is None

    assert len(urls) == (1 if memoized else 2)
    assert ("cannot be downloaded" in caplog.text) is not memoized


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validation_errors(template_dataset, tmp_path):
    not_hmmer = tmp_path / "plain.a3m"
    not_hmmer.write_text(f">query\n{TRAINING_QUERY}\n>some_hit\n{TRAINING_QUERY}\n")
    with pytest.raises(ValueError, match="pdb_seqres"):
        prepare_inference_template_inputs(
            _query_set(not_hmmer),
            TEMPLATE,
            _tps(tmp_path, structure_directory=template_dataset.mmcif_directory),
        )


@pytest.mark.parametrize(
    "name, match",
    [("entry.npz", "no longer supported"), ("hits.txt", "unsupported template")],
)
def test_alignment_file_format_is_checked(tmp_path, name, match):
    path = tmp_path / name
    path.touch()
    with pytest.raises(ValueError, match=match):
        prepare_inference_template_inputs(
            _query_set(path), TEMPLATE, _tps(tmp_path, fetch_missing_structures=True)
        )


# ---------------------------------------------------------------------------
# Template structures given directly
# ---------------------------------------------------------------------------


def _2q2k_chain_b_sequence() -> str:
    from openfold3.core.data.io.structure.cif import _load_ciffile
    from openfold3.core.data.primitives.structure.metadata import (
        get_asym_id_to_canonical_seq_dict,
    )

    return get_asym_id_to_canonical_seq_dict(_load_ciffile(MMCIFS / "2q2k.cif"))["B"]


def _cif_direct(ccd_path, query, *, chain_ids=None, paths=None, min_score=0.1):
    """Candidates of template structures given directly, in explicit mode (chain
    IDs given) or automatic mode."""
    ccd = SQLiteCCD(ccd_path)
    try:
        return build_cif_direct_candidates(
            ChainTemplateInput(
                None,
                query_sequence=query,
                cif_paths=tuple(paths or (MMCIFS / "2q2k.cif",)),
                cif_chain_ids=None if chain_ids is None else tuple(chain_ids),
            ),
            min_score=min_score,
            max_hits=4,
            ccd=ccd,
            letters=ccd.letters,
            chain_cache=None,
            memo=LRUMemo(0),
        )
    finally:
        ccd.close()


def test_cif_direct_automatic_mode_selects_matching_chain(template_ccd_sqlite):
    """Automatic mode picks the chain that matches the query sequence."""
    query = _2q2k_chain_b_sequence()
    (candidate,) = _cif_direct(template_ccd_sqlite, query)
    assert candidate.pdb_id == "2q2k"
    # Chains B and C are identical; both score 1.0
    assert candidate.label_chain_id in {"B", "C"}
    assert candidate.cif_path == MMCIFS / "2q2k.cif"
    assert candidate.idx_map.shape[0] == len(query)


def test_cif_direct_explicit_mode_uses_named_chain(template_ccd_sqlite):
    candidates = _cif_direct(
        template_ccd_sqlite, _2q2k_chain_b_sequence(), chain_ids=["C"]
    )
    assert [c.label_chain_id for c in candidates] == ["C"]


def test_cif_direct_automatic_mode_below_threshold_is_empty(template_ccd_sqlite):
    assert _cif_direct(template_ccd_sqlite, "W" * 20, min_score=0.9) == []


def test_cif_direct_chain_that_cannot_be_cleaned_spares_the_others(
    template_ccd_sqlite, tmp_path
):
    # Residue 5 of chain B gets a component the CCD does not have
    cif = tmp_path / "1kd8.cif"
    text = (MMCIFS / "1kd8.cif").read_text()
    cif.write_text(text.replace(" GLN B 2 5 ", " ZZZZ B 2 5 "))
    query = "EVKQLEAEVEEIESEVWHLENEVARLEKENAECEA"
    candidates = _cif_direct(template_ccd_sqlite, query, chain_ids=["A"], paths=[cif])
    assert [c.label_chain_id for c in candidates] == ["A"]


def test_cif_direct_missing_cif_is_skipped(template_ccd_sqlite):
    candidates = _cif_direct(
        template_ccd_sqlite,
        "ACDEFGHIKLMNPQRSTVWY",
        paths=[Path("/nonexistent/path/does_not_exist.cif")],
    )
    assert candidates == []


def test_cif_direct_explicit_mode_validation(template_ccd_sqlite):
    ccd = SQLiteCCD(template_ccd_sqlite)

    def chain(label):
        query_set = _query_set(
            template_cif_paths=[str(MMCIFS / "2q2k.cif")],
            template_cif_chain_ids=[label],
        )
        return query_set.queries["q"].chains[0]

    with pytest.raises(ValueError, match="no protein chain 'Z'"):
        ti.validate_cif_direct_explicit(chain("Z"), ccd, ccd.letters)
    ti.validate_cif_direct_explicit(chain("B"), ccd, ccd.letters)

    with (
        patch.object(ti, "_align_cif_chain", lambda *args: None),
        pytest.raises(ValueError, match="no residue of chain 'B' .* aligns"),
    ):
        ti.validate_cif_direct_explicit(chain("B"), ccd, ccd.letters)


def _with_shifted_coordinates(source: Path, destination: Path) -> Path:
    """A copy of a template structure with every other atom moved 5 A along x.

    The copy holds the same chains and sequences, so it is selected the same way;
    only its coordinates differ from the file the fixture directory holds.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    cif = pdbx.CIFFile.read(source)
    x = cif.block["atom_site"]["Cartn_x"].as_array(float)
    x[::2] += SHIFT
    cif.block["atom_site"]["Cartn_x"] = pdbx.CIFColumn(pdbx.CIFData(x))
    cif.write(destination)
    return destination


def _cif_direct_features(tmp_path, ccd_path, cif_path):
    """Template features of a query whose templates are the chains of one file."""
    query_set = _query_set(
        sequence=KD8_CHAIN_A,
        template_cif_paths=[str(cif_path)],
        template_cif_chain_ids=["A"],
    )
    # The fixture mmCIF directory holds the deposited 1kd8.cif
    tps = _tps(tmp_path / str(cif_path.name), structure_directory=MMCIFS)
    dataset = _dataset(query_set, tps, ccd_path)
    atom_array = make_query_atom_array({"A": KD8_CHAIN_A})
    return dataset.create_template_features(
        query_set.queries["q"], atom_array, len(np.unique(atom_array.token_id))
    )


@pytest.mark.parametrize(
    "name", ["1kd8.cif", "not_a_pdb_id.cif"], ids=["pdb_id_name", "other_name"]
)
def test_cif_direct_templates_come_from_the_given_file(
    tmp_path, template_ccd_sqlite, name
):
    """The coordinates of a directly given template are the given file's.

    Regression test for #406: the template was loaded from
    ``<structure directory>/<file name>`` instead, and downloaded when that file
    was absent, so an edited or undeposited structure was silently replaced by the
    entry of the same name, and a file whose name is not a PDB ID was dropped.

    The query names a copy of 1kd8 with shifted coordinates, while the fixture
    mmCIF directory holds the deposited file under the same name.
    """
    shifted = _with_shifted_coordinates(MMCIFS / "1kd8.cif", tmp_path / "given" / name)

    features = _cif_direct_features(tmp_path, template_ccd_sqlite, shifted)
    deposited = _cif_direct_features(tmp_path, template_ccd_sqlite, MMCIFS / "1kd8.cif")

    mask = features["template_pseudo_beta_mask"].numpy().astype(bool)
    assert mask.any(), "the given template was dropped"
    coords = features["template_pseudo_beta_coords"].numpy()[mask]
    deposited_coords = deposited["template_pseudo_beta_coords"].numpy()[mask]

    # Every coordinate is the deposited one or the deposited one plus the shift
    difference = np.abs(coords - deposited_coords)
    moved = np.isclose(difference, SHIFT, atol=1e-3)
    assert moved.any(), "the deposited file's coordinates were used"
    assert np.all(moved | np.isclose(difference, 0.0, atol=1e-3))


# ---------------------------------------------------------------------------
# Selection reports
# ---------------------------------------------------------------------------


def _reports(caplog) -> list[tuple[int, str]]:
    """Level and text of every logged selection report."""
    return [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.name == ti.logger.name and "  Source: " in r.getMessage()
    ]


def _prepare_report(query_set, tps, caplog, template=TEMPLATE) -> tuple[int, str]:
    with caplog.at_level(logging.INFO, logger=ti.logger.name):
        prepare_inference_template_inputs(query_set, template, tps)
    (report,) = _reports(caplog)
    # Everything there is to say about the alignment is in the report
    assert len([r for r in caplog.records if r.name == ti.logger.name]) == 1
    return report


def test_report_warns_when_every_hit_is_dropped(template_dataset, tmp_path, caplog):
    alignment = _alignment(template_dataset, tmp_path, ("3ghi",))
    gaps = "-" * (len(TRAINING_QUERY) - 3)
    with alignment.open("a") as f:
        f.write(f">1abc_A/1-3 mol:protein length:30\n{TRAINING_QUERY[:3]}{gaps}\n" * 2)
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)

    level, text = _prepare_report(_query_set(alignment), tps, caplog)

    assert level == logging.WARNING
    assert text.splitlines() == [
        "No templates for chains A, B of query q: none of the 3 hits could be used.",
        f"  Alignment: {alignment}",
        "  Source: file given in the query; hits aligned as in the file",
        "  Dropped: 2 too short (too_short), 1 released after 2021-09-30",
    ]


def test_report_of_selected_templates_is_info(template_dataset, tmp_path, caplog):
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)
    query_set = _query_set(_alignment(template_dataset, tmp_path))

    level, text = _prepare_report(query_set, tps, caplog)

    assert level == logging.INFO
    assert text.startswith(
        "Templates for chains A, B of query q: 4 selected from the first 5 of 5 hits."
    )
    assert text.endswith("  Dropped: 1 released after 2021-09-30")


def test_report_counts_hit_table_rows_that_cannot_be_built(
    template_dataset, tmp_path, caplog
):
    """Hits of a hit table are dropped before they become alignment rows."""
    m8 = _m8(tmp_path / "hits.m8", ["9zzz_A", "3ghi_A", "1abc_Z", "nochain"])
    query_set = _query_set(m8)
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)

    level, text = _prepare_report(query_set, tps, caplog)

    assert level == logging.WARNING
    assert "none of the 4 hits could be used" in text
    assert (
        "  Source: file given in the query; hits aligned to the query by OpenFold3 "
        "with Kalign\n"
    ) in text
    assert "2 structure not found or unusable (no_metadata)" in text
    assert "1 released after 2021-09-30" in text
    assert "(bad_description)" in text


def test_report_names_a_colabfold_search(template_dataset, tmp_path, caplog):
    query_set = _query_set(_m8(tmp_path / "hits.m8", ["1abc_A", "1abc_A"]))
    (chain,) = query_set.queries["q"].chains
    chain._template_alignment_origin = TemplateAlignmentOrigin.COLABFOLD
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)

    level, text = _prepare_report(query_set, tps, caplog)

    assert level == logging.INFO
    assert "  Source: ColabFold search in this run; " in text
    assert "1 same as an earlier hit" in text


@pytest.mark.parametrize("arrays", [True, False], ids=["arrays", "no_arrays"])
def test_report_without_anything_to_resolve(template_dataset, tmp_path, caplog, arrays):
    """Runs that resolve no structure are reported too, and a hit without a usable
    structure that is also too recent counts as too recent."""
    tps = _tps(
        tmp_path,
        metadata_path=template_dataset.metadata_path,
        structure_array_directory=template_dataset.structure_array_directory
        if arrays
        else None,
    )
    query_set = _query_set(_alignment(template_dataset, tmp_path))

    level, text = _prepare_report(query_set, tps, caplog)

    assert level == (logging.INFO if arrays else logging.WARNING)
    n = 1 if arrays else 4
    assert f"{n} structure file unavailable (no_structure)" in text
    assert "1 released after 2021-09-30" in text


def test_report_counts_hits_realigned_to_their_structure(
    template_dataset, tmp_path, caplog
):
    alignment = _alignment(template_dataset, tmp_path, ("1abc", "2def"))
    # A wrong span and full length: the residues are not where the row says
    text = alignment.read_text()
    row = re.search(r">1abc_A/1-(\d+) mol:protein length:(\d+)", text)
    end = int(row[1]) + 1
    alignment.write_text(
        text.replace(row[0], f">1abc_A/2-{end} mol:protein length:{end + 50}")
    )
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)

    _, text = _prepare_report(_query_set(alignment), tps, caplog)

    assert "; 1 hit realigned to its structure with Kalign\n" in text + "\n"


def test_report_names_the_spent_structure_limit(template_dataset, tmp_path, caplog):
    tps = _tps(
        tmp_path,
        structure_directory=template_dataset.mmcif_directory,
        max_prepare_resolves=1,
    )
    alignment = _alignment(template_dataset, tmp_path, ("3ghi", "1abc", "2def"))

    level, text = _prepare_report(_query_set(alignment), tps, caplog)

    assert level == logging.WARNING
    assert "2 structure not found or unusable (no_metadata)" in text
    assert "max_prepare_resolves (1)" in text


def test_report_of_a_timeout_does_not_claim_a_finished_search(
    template_dataset, tmp_path, caplog
):
    def timed_out(timeout, func, args=(), kwargs=None):
        func(*args)
        raise ti.FunctionTimedOut("", timeout, func, args, kwargs)

    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)
    query_set = _query_set(_alignment(template_dataset, tmp_path, ("3ghi",)))
    with patch.object(ti, "func_timeout", timed_out):
        level, text = _prepare_report(query_set, tps, caplog)
    assert level == logging.WARNING
    assert text.startswith(
        "No templates found before the time limit for chains A, B of query q"
    )
    assert f"  Problem: stopped after {tps.preprocess_timeout} s, " in text


def test_report_of_another_query_replaces_the_warning_at_getitem(
    template_dataset, tmp_path, caplog
):
    query_set = _query_set(
        _alignment(template_dataset, tmp_path), sequence=TRAINING_QUERY[:-1] + "A"
    )
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)

    level, text = _prepare_report(query_set, tps, caplog)

    assert level == logging.WARNING
    assert text.startswith(
        "No templates for chains A, B of query q: the alignment could not be used."
    )
    assert "  Problem: not computed for this query sequence (" in text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _, features = _getitem(query_set, tps, template_dataset.ccd_path)
    assert (features["template_restype"].numpy() == GAP).all()
    assert "cannot be used" not in caplog.text


def test_report_of_an_unreadable_hit_table(template_dataset, tmp_path, caplog):
    m8 = tmp_path / "hits.m8"
    m8.write_text("101\t1abc_A\t0.5\n")
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)

    level, text = _prepare_report(_query_set(m8), tps, caplog)

    assert level == logging.WARNING
    assert "  Problem: the file cannot be read: " in text
    assert "3 columns, not 12 or 13" in text


def test_report_of_an_unexpected_error_has_its_traceback(
    template_dataset, tmp_path, caplog
):
    query_set = _query_set(_alignment(template_dataset, tmp_path))
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)
    with patch.object(ti, "new_rep_scan_state", side_effect=RuntimeError("boom")):
        level, text = _prepare_report(query_set, tps, caplog)

    assert level == logging.ERROR
    assert "  Problem: unexpected error: RuntimeError: boom\n" in text
    assert "Traceback (most recent call last)" in text


def test_report_of_a_broken_file_keeps_the_rows_before(
    template_dataset, tmp_path, caplog
):
    open_reader = ti.open_alignment_reader

    def open_broken(source, *, settings):
        reader = open_reader(source, settings=settings)
        produce = reader._produce
        reader._produce = lambda n: (produce(n)[0], "truncated")
        return reader

    query_set = _query_set(_alignment(template_dataset, tmp_path, ("1abc", "2def")))
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)
    with patch.object(ti, "open_alignment_reader", open_broken):
        level, text = _prepare_report(query_set, tps, caplog)

    assert level == logging.WARNING
    assert "2 selected from the first 2 of 2 hits" in text
    assert "  Problem: the file is broken from hit row 3 on; " in text


def test_report_is_logged_once_per_alignment_and_sequence(
    template_dataset, tmp_path, caplog
):
    chain = _query_set(_alignment(template_dataset, tmp_path)).queries["q"].chains[0]
    query_set = InferenceQuerySet.model_validate(
        {
            "queries": {
                f"q{i}": {"query_name": f"q{i}", "chains": [chain.model_dump()]}
                for i in range(5)
            }
        }
    )
    tps = _tps(tmp_path, structure_directory=template_dataset.mmcif_directory)

    _, text = _prepare_report(query_set, tps, caplog)

    assert (
        "chains A, B of query q0; chains A, B of query q1; chains A, B of query q2; "
        "and 2 more queries: "
    ) in text
