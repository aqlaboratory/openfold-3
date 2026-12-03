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

"""Builds the template structure arrays and the template metadata index.

One pass over a flat mmCIF mirror (lowercase ``<pdb>.cif`` files): each entry is
parsed and cleaned once, and from that one structure the builder writes the per-chain
structure arrays (``<pdb>/<pdb>_<label>.npz``) and the metadata record of every
protein chain (``openfold3/core/data/io/structure/template_metadata.py``).

Both outputs are written under temporary names and published only once no release
date is later than ``--snapshot-date``. Neither output may exist.

Example:
    python scripts/data_preprocessing/build_template_metadata.py \\
        --mmcif-directory /data/pdb-mmcif-2026-10 \\
        --snapshot-date 2026-10-15 \\
        --ccd-file /data/ccd/components.2026-10-15.sqlite \\
        --structure-array-directory /data/template_structure_arrays/2026-10-15 \\
        --output-path /data/template_metadata/template_metadata.v1.2026-10-15.sqlite
"""

import logging
import multiprocessing
import os
import shutil
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
from pathlib import Path
from typing import cast

import click

from openfold3.core.data.io.structure.ccd_sqlite import SQLiteCCD, open_ccd
from openfold3.core.data.io.structure.template_metadata import (
    IndexEntryResult,
    IndexEntryTask,
    TemplateMetadataInfo,
    build_index_entry,
    write_template_metadata_sqlite,
)

logger = logging.getLogger(__name__)


class TemplateMetadataBuildError(RuntimeError):
    """A build whose checks failed; nothing was published."""


def mirror_entries(mmcif_directory: Path) -> list[str]:
    """Sorted entry IDs of a flat ``<pdb>.cif`` mirror."""
    return sorted(
        entry.name[: -len(".cif")]
        for entry in os.scandir(mmcif_directory)
        if entry.name.endswith(".cif")
    )


def _run_tasks(
    tasks: list[IndexEntryTask], n_processes: int, chunksize: int
) -> Iterator[IndexEntryResult]:
    """Results of the tasks, in order; a worker that dies fails the build."""
    if n_processes <= 1:
        yield from map(build_index_entry, tasks)
        return
    with ProcessPoolExecutor(
        n_processes, mp_context=multiprocessing.get_context("forkserver")
    ) as executor:
        yield from executor.map(build_index_entry, tasks, chunksize=chunksize)


def build_template_metadata(
    *,
    mmcif_directory: Path,
    snapshot_date: date,
    ccd_file: Path,
    structure_array_directory: Path,
    output_path: Path,
    n_processes: int = 128,
    chunksize: int = 8,
) -> TemplateMetadataInfo:
    """Builds the structure arrays and the metadata index of an mmCIF mirror.

    Args:
        mmcif_directory (Path):
            Flat mirror of ``<pdb>.cif`` files with lowercase names.
        snapshot_date (date):
            Copy date of the mirror; no written release date may be later.
        ccd_file (Path):
            CCD SQLite used to clean the structures; its one-letter table is copied
            into the index.
        structure_array_directory (Path):
            Directory to create for the arrays. Must not exist.
        output_path (Path):
            Index file to create. Must not exist.
        n_processes (int):
            Worker processes; 1 builds in this process.
        chunksize (int):
            Entries per worker task.

    Returns:
        TemplateMetadataInfo:
            The written meta row.

    Raises:
        FileExistsError:
            If an output exists.
        TemplateMetadataBuildError:
            If the mirror has no ``<pdb>.cif`` files, or a release date is later than
            the snapshot date. Nothing is published.
    """
    for path in (output_path, structure_array_directory):
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")

    ccd = cast(SQLiteCCD, open_ccd(ccd_file))
    letter_table_sha1 = ccd.letter_table_sha1
    letters = ccd.letters
    ccd.close()

    entries = mirror_entries(mmcif_directory)
    if not entries:
        raise TemplateMetadataBuildError(
            f"No <pdb_id>.cif files in {mmcif_directory}. The mirror must be flat "
            "and uncompressed."
        )
    logger.info(
        f"Building template metadata for {len(entries)} entries of {mmcif_directory} "
        f"with {n_processes} processes"
    )

    staging = structure_array_directory.parent / (
        f".{structure_array_directory.name}.tmp-{os.getpid()}"
    )
    staged_index = output_path.parent / f".{output_path.name}.staged-{os.getpid()}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True)

    rows: list[tuple[str, bytes]] = []
    n_without_records = 0
    max_release: tuple[date, str] | None = None
    try:
        tasks = [
            IndexEntryTask(
                pdb_id=entry,
                cif_path=mmcif_directory / f"{entry}.cif",
                structure_array_directory=staging,
                ccd_path=ccd_file,
            )
            for entry in entries
        ]
        for result in _run_tasks(tasks, n_processes, chunksize):
            rows.extend(result.rows)
            if result.release_date is None:
                n_without_records += 1
            elif max_release is None or result.release_date > max_release[0]:
                max_release = (result.release_date, result.pdb_id)

        if max_release is not None and max_release[0] > snapshot_date:
            raise TemplateMetadataBuildError(
                f"Entry {max_release[1]} was released on {max_release[0]}, after the "
                f"snapshot date {snapshot_date}. Pass the date the mirror was copied."
            )
        if n_without_records:
            logger.warning(
                f"{n_without_records} of {len(entries)} entries have no records"
            )

        info = TemplateMetadataInfo(
            snapshot_date=snapshot_date, letter_table_sha1=letter_table_sha1
        )
        # The complete index is written (and its keys checked) before anything is
        # published; then the arrays, then the index, which a hard link publishes
        # only if the path is still free. If that fails, the arrays are taken back.
        write_template_metadata_sqlite(rows, staged_index, info=info, letters=letters)
        for path in (output_path, structure_array_directory):
            if path.exists():
                raise FileExistsError(f"Output already exists: {path}")
        structure_array_directory.parent.mkdir(parents=True, exist_ok=True)
        os.rename(staging, structure_array_directory)
        try:
            os.link(staged_index, output_path)
        except BaseException:
            os.rename(structure_array_directory, staging)
            raise
        return info
    finally:
        staged_index.unlink(missing_ok=True)
        if staging.exists():
            shutil.rmtree(staging)


@click.command()
@click.option(
    "--mmcif-directory",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    required=True,
    help="Flat mirror of <pdb_id>.cif files (e.g. 1ubq.cif).",
)
@click.option(
    "--snapshot-date",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    required=True,
    help=(
        "Date the mirror was copied (YYYY-MM-DD). Must not be earlier than any "
        "release date, and must appear in the output file name."
    ),
)
@click.option(
    "--ccd-file",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    required=True,
    help="CCD SQLite (scripts/data_preprocessing/build_ccd_sqlite.py).",
)
@click.option(
    "--structure-array-directory",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    required=True,
    help="Directory to create for the structure arrays. Must not exist.",
)
@click.option(
    "--output-path",
    type=click.Path(file_okay=True, dir_okay=False, path_type=Path),
    required=True,
    help="Index file (.sqlite) to create. Must not exist.",
)
@click.option("--n-processes", type=click.IntRange(min=1), default=128)
@click.option("--chunksize", type=click.IntRange(min=1), default=8)
def main(
    mmcif_directory: Path,
    snapshot_date: datetime,
    ccd_file: Path,
    structure_array_directory: Path,
    output_path: Path,
    n_processes: int,
    chunksize: int,
) -> None:
    """Builds the template structure arrays and the template metadata index."""
    logging.basicConfig(level=logging.INFO)
    snapshot = snapshot_date.date()

    if output_path.suffix != ".sqlite":
        raise click.BadParameter(
            f"{output_path} must end in .sqlite.", param_hint="--output-path"
        )
    if snapshot.isoformat() not in output_path.name:
        raise click.BadParameter(
            f"The file name of {output_path} must contain the snapshot date "
            f"{snapshot.isoformat()}.",
            param_hint="--output-path",
        )
    build_template_metadata(
        mmcif_directory=mmcif_directory,
        snapshot_date=snapshot,
        ccd_file=ccd_file,
        structure_array_directory=structure_array_directory,
        output_path=output_path,
        n_processes=n_processes,
        chunksize=chunksize,
    )


if __name__ == "__main__":
    main()
