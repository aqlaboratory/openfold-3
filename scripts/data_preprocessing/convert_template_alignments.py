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

"""Converts raw PDB template alignments into a PDB alignment store (SQLite).

Every ``<alignment-root>/<rep>/<filename>`` is parsed with the fixed-stride Stockholm
reader (with its prefix-parse fallback) and written, in key order, by a single writer
process. Empty files are stored as ``EMPTY_OK`` (with the ``EMPTY_TEMPLATE_OK``
marker) or ``EMPTY_UNMARKED``, unreadable ones as ``ERROR``; representatives without
the file get no entry.

The store is written to ``--out``, which must not exist; build it at a staging path,
check it, then move it to its versioned location.
"""

import functools
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import click

from openfold3.core.data.io.sequence.template_alignment.sqlite_chunks import (
    encode_store_entry_from_root,
    write_alignment_store,
)

logger = logging.getLogger(__name__)

# Representatives per worker task
_CHUNKSIZE = 8
# Worker tasks submitted but not yet written, per worker. Results are written in order,
# so this must cover a large alignment holding up the writer while the other workers go
# on; it still bounds the backlog
_BUFFERED_CHUNKS_PER_WORKER = 16


def _keys(alignment_root: Path) -> list[str]:
    """The representatives, in the order of their store records (``<rep>|...``)."""
    with os.scandir(alignment_root) as it:
        keys = {entry.name for entry in it if entry.is_dir()}
    return sorted(keys, key=lambda key: key + "|")


@click.command()
@click.option(
    "--alignment-root",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    required=True,
    help="Directory with one subdirectory per representative.",
)
@click.option(
    "--filename",
    default="hmm_output.sto",
    show_default=True,
    help="Alignment file name inside each representative directory.",
)
@click.option(
    "--out",
    type=click.Path(file_okay=True, dir_okay=False, path_type=Path),
    required=True,
    help="Output .sqlite path. Must not exist.",
)
@click.option(
    "--workers",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Parse processes (the store is written by this process only).",
)
def main(alignment_root: Path, filename: str, out: Path, workers: int) -> None:
    """Builds the PDB alignment store from raw template alignments."""
    logging.basicConfig(level=logging.INFO)
    if out.suffix != ".sqlite":
        raise click.BadParameter(f"{out} must end in .sqlite.", param_hint="--out")

    keys = _keys(alignment_root)
    logger.info(f"Converting {len(keys)} representatives from {alignment_root}")
    encode = functools.partial(encode_store_entry_from_root, alignment_root, filename)
    n_entries = 0

    def entries(results):
        nonlocal n_entries
        for entry in results:
            if entry is not None:
                n_entries += 1
                yield entry

    if workers == 1:
        write_alignment_store(
            out, entries(map(encode, keys)), source_root=alignment_root
        )
    else:
        executor = ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("forkserver")
        )
        try:
            write_alignment_store(
                out,
                # buffersize bounds the encoded entries waiting for the writer, which
                # would otherwise all be held in this process if it falls behind
                entries(
                    executor.map(
                        encode,
                        keys,
                        chunksize=_CHUNKSIZE,
                        buffersize=_BUFFERED_CHUNKS_PER_WORKER * workers,
                    )
                ),
                source_root=alignment_root,
            )
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    click.echo(f"Wrote {n_entries} entries to {out}")


if __name__ == "__main__":
    main()
