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

"""Template preprocessing settings and the template structure preprocessing pipeline.

Templates are selected from the raw template alignments when samples are loaded
(training) or when the inference inputs are prepared
(``pipelines/preprocessing/template_inference.py``). The only offline step kept here
writes per-chain structure arrays from template structure files.
"""

import logging
import multiprocessing as mp
import os
from multiprocessing.pool import Pool, ThreadPool
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from biotite.structure import AtomArray
from biotite.structure.io.pdbx import CIFFile
from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    PositiveInt,
    PrivateAttr,
    model_validator,
)
from pydantic import ConfigDict as PydanticConfigDict
from tqdm import tqdm

from openfold3.core.config.config_utils import (
    CCDPathOrNone,
    FilePathOrNone,
    _convert_molecule_type,
    _ensure_list,
)
from openfold3.core.data.io.structure.atom_array import write_atomarray_to_npz
from openfold3.core.data.io.structure.ccd_sqlite import CCDLike, open_ccd
from openfold3.core.data.io.structure.cif import parse_mmcif
from openfold3.core.data.primitives.structure.template import (
    clean_template_atom_array,
)
from openfold3.core.data.resources.residues import (
    MoleculeType,
)

logger = logging.getLogger(__name__)

# Template files of an inference run, under its template output directory
#: Template structures downloaded for the run
TEMPLATE_STRUCTURES_DIRNAME = "template_structures"
#: Structure arrays written for the run
TEMPLATE_STRUCTURE_ARRAYS_DIRNAME = "template_structure_arrays"
#: Template alignments converted from hit tables
TEMPLATE_ALIGNMENTS_DIRNAME = "template_alignments"
#: The run-local template metadata index
TEMPLATE_METADATA_FILENAME = "template_metadata.sqlite"
#: Template structure file formats read at inference
TEMPLATE_STRUCTURE_FILE_FORMATS = ("cif",)

#: Fields removed from TemplatePreprocessorSettings, with where the setting lives now
#: (None: removed, with no replacement). Template selection is configured in the
#: template settings of each dataset; the meanings of the new fields can differ.
_REMOVED_FIELDS: dict[str, str | None] = {
    "max_seq_id": "template.filter.max_subsequence_ratio (there is no identity cap)",
    "min_align": "template.filter.min_align_ratio",
    "min_len": "template.filter.min_hit_length",
    "min_f_resolved": (
        "template.filter.min_resolved_fraction (default 0.10; it measures the "
        "aligned template residues, where the old field measured whole-chain "
        "backbone resolution)"
    ),
    "max_templates": "template.max_hits (default 20)",
    "min_release_date_diff": (
        "template.min_release_date_diff_days (training datasets; inference queries "
        "have no release date)"
    ),
    "max_release_date": (
        "template.max_release_date (at inference "
        "dataset_config_kwargs.template.max_release_date, default: no cutoff)"
    ),
    "mode": None,
    "create_logs": None,
    "log_directory": None,
    "max_sequences_parse": None,
    "create_precache": None,
    "precache_directory": None,
    "cache_directory": None,
    "template_alignment_directory": None,
    "alignment_representatives_fasta": None,
}


class TemplatePreprocessorSettings(BaseModel):
    """Settings for preparing template inputs and template structures.

    Template selection (the hit filter, the number of hits and the release date
    cutoffs) is set in the template settings of each dataset, not here. Removed
    fields are an error, whatever their value (see ``_REMOVED_FIELDS``).

    Attributes:
        moltypes (list[MoleculeType]):
            List of molecule types to preprocess templates for.
        cif_direct_min_score (float):
            Minimum sequence identity times coverage of a template structure chain
            given directly (CIF-direct) without chain IDs, for the chain to be used.
        fetch_missing_structures (bool):
            Whether to fetch template structures missing locally from the PDB.
            Requires internet access.
        preparse_structures (bool):
            Whether to keep each downloaded template structure file and also write
            its used chains as structure arrays under the output directory.
        n_processes (int):
            Number of processes to use for template preprocessing.
        worker_pool (Literal["process", "thread"]):
            Whether the ``n_processes`` workers are separate processes or threads in
            the calling process.
        chunksize (int):
            Number of tasks per worker in multiprocessing.
        preprocess_timeout (int):
            Maximum time in seconds allowed for preparing the templates of a single
            template alignment. Defaults to 300. A preparation that runs out of time
            keeps the templates found so far.
        structure_directory (Path | None):
            Directory containing raw template structures (read only when set by the
            user). If unset, downloads go to ``<output_directory>/template_structures``.
        structure_file_format (str):
            File format of the template structures: "cif". Set
            ``preparse_structures`` to write structure arrays, and
            ``structure_array_directory`` to read preparsed structure arrays.
        output_directory (Path | None):
            Directory for the template files of a run. Defaults to a temporary
            directory, which an inference run replaces with its own output directory.
        save_template_data (bool):
            Whether to keep the default template directory of an inference run after
            the run. Takes precedence over ``cleanup_msa_dir``.
        structure_array_directory (Path | None):
            Directory of preparsed template structure arrays. At inference: the
            structure arrays of the global metadata index, read only. For
            ``TemplateStructurePreprocessor``: where the arrays are written.
        ccd_file_path (Path | None):
            Path to a CCD SQLite file (built with
            scripts/data_preprocessing/build_ccd_sqlite.py). If None, biotite's
            bundled CCD is used.
        metadata_path (FilePath | None):
            SQLite index of template chain metadata (release dates, sequences and
            resolved residues), built by
            scripts/data_preprocessing/build_template_metadata.py. Hits it does not
            cover are resolved from template structure files.
        max_prepare_resolves (int):
            Maximum number of template structures resolved from structure files or
            downloaded per template alignment while preparing inference inputs.
        run_metadata_path (Path | None):
            Set while preparing inference inputs: the run's own template metadata
            index, covering the hits resolved for this run.
        run_structure_array_directory (Path | None):
            Set while preparing inference inputs: the run's template structure arrays.
        run_structure_directory (Path | None):
            Set while preparing inference inputs: where the run's template structures
            are downloaded to.
        run_alignment_paths (dict[str, str | None]):
            Set while preparing inference inputs: the template alignment written for
            each input alignment that is read in a converted form, or None if none was
            written.
    """

    model_config = PydanticConfigDict(extra="forbid")
    moltypes: Annotated[
        list[MoleculeType],
        BeforeValidator(lambda v: _convert_molecule_type(_ensure_list(v))),
    ] = [MoleculeType.PROTEIN]
    cif_direct_min_score: float = 0.1

    fetch_missing_structures: bool = True
    preparse_structures: bool = True
    n_processes: int = 1
    worker_pool: Literal["process", "thread"] = "process"
    chunksize: int = 1
    preprocess_timeout: int = 300

    structure_directory: Path | None = None
    structure_file_format: str = "cif"
    output_directory: Path | None = None
    save_template_data: bool = False

    structure_array_directory: Path | None = None

    ccd_file_path: CCDPathOrNone = None

    metadata_path: FilePathOrNone = None
    max_prepare_resolves: PositiveInt = 200
    run_metadata_path: Path | None = None
    run_structure_array_directory: Path | None = None
    run_structure_directory: Path | None = None
    run_alignment_paths: dict[str, str | None] = Field(default_factory=dict)
    _implicit_paths: set[str] = PrivateAttr(default_factory=set)
    _output_directory_is_run_default: bool = PrivateAttr(default=False)
    _run_owned_output_directory: Path | None = PrivateAttr(default=None)

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        # Presence decides, not the value: null and the old defaults are errors too
        found = [name for name in _REMOVED_FIELDS if name in data]
        if found:
            items = "; ".join(
                f"{name} -> set {_REMOVED_FIELDS[name]}"
                if _REMOVED_FIELDS[name] is not None
                else f"{name} (removed, no replacement)"
                for name in found
            )
            raise ValueError(
                f"template_preprocessor_settings contains removed fields: {items}. "
                "Delete these keys (any value, null included, is an error); template "
                "selection is set in the dataset's template settings."
            )
        return data

    @model_validator(mode="after")
    def _prepare_output_directories(self) -> "TemplatePreprocessorSettings":
        if self.structure_file_format not in TEMPLATE_STRUCTURE_FILE_FORMATS:
            raise NotImplementedError(
                f"structure_file_format {self.structure_file_format} was provided but "
                "only mmCIF template structures (cif) are supported, due to "
                "metadata requirements of the template pipeline."
            )

        if self.output_directory is None:
            from openfold3.core.data.tools.utils import _get_of3_tmpdir_path

            self.output_directory = _get_of3_tmpdir_path("template_data")
            self._implicit_paths.add("output_directory")
        if self.structure_directory is None:
            self.structure_directory = (
                self.output_directory / TEMPLATE_STRUCTURES_DIRNAME
            )
            self._implicit_paths.add("structure_directory")

        # The temporary default output directory is created only once a run uses it
        if "output_directory" not in self._implicit_paths:
            self.output_directory.mkdir(parents=True, exist_ok=True)
            self.structure_directory.mkdir(parents=True, exist_ok=True)
        elif "structure_directory" not in self._implicit_paths:
            self.structure_directory.mkdir(parents=True, exist_ok=True)
        return self

    def _set_inference_output_directory(self, output_directory: Path) -> None:
        """Use the inference output directory in place of the temporary default."""
        if self._run_owned_output_directory is not None:
            raise RuntimeError(
                "Cannot change the template output directory while it is in use"
            )
        if "output_directory" not in self._implicit_paths:
            return
        self.output_directory = Path(output_directory)
        if "structure_directory" in self._implicit_paths:
            self.structure_directory = (
                self.output_directory / TEMPLATE_STRUCTURES_DIRNAME
            )
        self._output_directory_is_run_default = True

    def ensure_output_directories(self) -> None:
        """Creates the template output directory before template files of a run are
        written.

        A default output directory of an inference run must not exist yet: it is
        created for, and owned by, this run (and removed with its intermediates).
        """
        if self.output_directory is None:
            raise ValueError(
                "Template preparation requires template_preprocessor_settings."
                "output_directory."
            )
        if self._run_owned_output_directory == self.output_directory:
            return
        self.output_directory.mkdir(
            parents=True, exist_ok=not self._output_directory_is_run_default
        )
        if self._output_directory_is_run_default:
            self._run_owned_output_directory = self.output_directory

    def _record_output_directory_removed(self) -> None:
        """Clear the record after cleanup."""
        self._run_owned_output_directory = None


def _make_worker_pool(
    worker_pool: Literal["process", "thread"], n_processes: int
) -> Pool:
    """Creates the pool that template preprocessing runs its workers in.

    Process workers run in parallel. Thread workers run in the calling process, which
    spares process startup and keeps them within reach of debuggers and tests.
    """
    if worker_pool == "thread":
        return ThreadPool(n_processes)
    return mp.Pool(n_processes)


class TemplateStructurePreprocessor:
    """Preprocessing pipeline for template structures.

    Pre-parses and cleans up structure files for downstream template processing.
    Saves per-chain AtomArray .npz files for each template structure.
    """

    def __init__(self, config: TemplatePreprocessorSettings) -> None:
        self.moltypes = config.moltypes

        self.n_processes = config.n_processes
        self.worker_pool = config.worker_pool
        self.chunksize = config.chunksize

        self.structure_directory = config.structure_directory
        self.structure_file_format = config.structure_file_format
        self.structure_array_directory = config.structure_array_directory

        # CCD SQLite, or biotite's bundled CCD if unset; only the meta row is read here
        self.ccd = open_ccd(config.ccd_file_path)

        self.template_entry_ids = [
            f.stem
            for f in list(
                self.structure_directory.glob(f"*.{self.structure_file_format}")
            )
        ]

        if not self.template_entry_ids:
            logger.warning(
                "No template structure files found in %s with format %s",
                self.structure_directory,
                self.structure_file_format,
            )
            return

        logger.info(
            "Found %d template structures to process.", len(self.template_entry_ids)
        )

    def __call__(self) -> None:
        if not self.template_entry_ids:
            return
        if self.structure_array_directory is None:
            raise RuntimeError(
                "template_preprocessor_settings.structure_array_directory is required "
                "to write template structure arrays (it is not derived from "
                "output_directory)"
            )
        self.structure_array_directory.mkdir(parents=True, exist_ok=True)
        with _make_worker_pool(self.worker_pool, self.n_processes) as pool:
            for _ in tqdm(
                pool.imap_unordered(
                    self._preprocess_template_structure_for_template,
                    self.template_entry_ids,
                    chunksize=self.chunksize,
                ),
                total=len(self.template_entry_ids),
                desc="Preprocessing template structures into structure arrays",
            ):
                pass

    def _preprocess_template_structure_for_template(
        self,
        template_entry_id: str,
    ) -> None:
        try:
            preprocess_template_structure_for_template(
                self.structure_directory
                / f"{template_entry_id}.{self.structure_file_format}",
                self.structure_array_directory / f"{template_entry_id}",
                self.ccd,
                self.moltypes,
            )
        except Exception:
            logger.error(
                "Failed to preprocess template structure %s",
                template_entry_id,
                exc_info=True,
            )


def preprocess_template_structure_for_template(
    template_structure_file: Path,
    template_structure_array_subdirectory: Path,
    ccd: CCDLike,
    moltypes: np.ndarray[int],
) -> tuple[CIFFile, AtomArray]:
    """Preparse and process a template structure."""
    # Parse template structure
    cif_file, atom_array = parse_mmcif(template_structure_file)

    # Sanitize template structure
    atom_array = clean_template_atom_array(atom_array, cif_file, None, ccd)

    # Save template structure for each chain separately
    chain_ids = np.unique(atom_array.chain_id)
    chain_id_to_mol_type = {}
    for chain_id in chain_ids:
        # Find molecule type of chain and save if included
        atom_array_chain = atom_array[atom_array.chain_id == chain_id]
        chain_mol_type = list(set(atom_array_chain.molecule_type_id))
        if len(chain_mol_type) > 1:
            raise ValueError(
                f"Multiple molecule types found in chain {chain_id} of "
                f"template {template_structure_file.stem}."
            )
        chain_mol_type = chain_mol_type[0]
        if chain_mol_type in moltypes:
            chain_id_to_mol_type[chain_id] = chain_mol_type
            if not template_structure_array_subdirectory.exists():
                os.makedirs(template_structure_array_subdirectory)
            write_atomarray_to_npz(
                atom_array=atom_array_chain,
                output_file=template_structure_array_subdirectory
                / f"{template_structure_file.stem}_{chain_id}.npz",
            )

    if len(chain_id_to_mol_type) > 0:
        np.savez_compressed(
            template_structure_array_subdirectory / "chain_id_to_moltype.npz",
            **{"chain_id_to_mol_type": chain_id_to_mol_type},
        )
    return cif_file, atom_array
