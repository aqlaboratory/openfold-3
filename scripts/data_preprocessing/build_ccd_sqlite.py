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

"""Builds a CCD SQLite from a components.cif file.

The CCD SQLite stores each component's CIF data block (compressed), the protein
one-letter table derived from the CCD and a meta row with the source date and hashes.
Point the ``ccd_file`` / ``ccd_file_path`` config fields at the output.

Usage:
    export PYTHONPATH="/path/to/openfold3":$PYTHONPATH
    python scripts/data_preprocessing/build_ccd_sqlite.py \
        --components-cif <components.cif> \
        --source-date <YYYY-MM-DD> \
        --output-path <components.YYYY-MM-DD.sqlite>
"""

import logging
from datetime import datetime
from pathlib import Path

import click

from openfold3.core.data.io.structure.ccd_sqlite import write_ccd_sqlite


@click.command()
@click.option(
    "--components-cif",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    required=True,
    help="The CCD in CIF format (components.cif).",
)
@click.option(
    "--source-date",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    required=True,
    help="Release date of the CCD (YYYY-MM-DD), recorded in the meta row.",
)
@click.option(
    "--output-path",
    type=click.Path(file_okay=True, dir_okay=False, path_type=Path),
    required=True,
    help="Output .sqlite path. Must not exist.",
)
def main(components_cif: Path, source_date: datetime, output_path: Path) -> None:
    """Builds a CCD SQLite from a components.cif file."""
    logging.basicConfig(level=logging.INFO)

    meta = write_ccd_sqlite(components_cif, output_path, source_date=source_date.date())
    click.echo(f"Wrote {output_path} (letter_table_sha1 {meta['letter_table_sha1']})")


if __name__ == "__main__":
    main()
