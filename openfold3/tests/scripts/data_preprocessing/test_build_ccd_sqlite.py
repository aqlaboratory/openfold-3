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

"""Tests for the CCD SQLite builder CLI."""

from datetime import date
from pathlib import Path

import pytest
from click.testing import CliRunner

from openfold3.core.data.io.structure.ccd_sqlite import SQLiteCCD, write_ccd_sqlite
from scripts.data_preprocessing.build_ccd_sqlite import main

# compression.zstd is in the standard library from Python 3.14
pytest.importorskip("compression.zstd")

CCD_EXCERPT = Path(__file__).parents[2] / "test_data" / "ccd" / "components.excerpt.cif"


def test_build_ccd_sqlite(tmp_path):
    out = tmp_path / "components.2026-02-24.sqlite"
    result = CliRunner().invoke(
        main,
        [
            "--components-cif",
            str(CCD_EXCERPT),
            "--source-date",
            "2026-02-24",
            "--output-path",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output

    ccd = SQLiteCCD(out)
    assert ccd["MSE"]["chem_comp"]["one_letter_code"].as_item() == "M"
    assert ccd.info["source_date"] == "2026-02-24"
    assert ccd.letter_table_sha1 in result.output
    ccd.close()


def test_input_without_data_blocks_writes_nothing(tmp_path):
    # e.g. a gzipped components.cif.gz
    empty = tmp_path / "components.cif"
    empty.write_bytes(b"")
    out = tmp_path / "components.sqlite"
    with pytest.raises(ValueError, match="No CIF data blocks"):
        write_ccd_sqlite(empty, out, source_date=date(2026, 2, 24))
    assert not out.exists()
