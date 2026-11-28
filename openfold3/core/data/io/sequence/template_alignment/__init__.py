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

"""Readers of template alignments (hmmsearch/hmmalign output against pdb_seqres).

The reader follows from the source; there is no backend setting:
- an entry of the PDB alignment store (``kind == "sqlite"``): ``SqliteChunkReader``;
- ``.sto`` / ``.sto.zst``: ``StoStrideReader`` (continues with the prefix parse when
  a file does not have the fixed layout);
- ``.a3m`` / ``.a3m.zst``: ``A3mReader``.
Anything else raises ``AlignmentReadError(UNSUPPORTED_SUFFIX)``; ``.m8`` hits must
first be converted at ``prepare_data``.
"""

from openfold3.core.data.io.sequence.template_alignment.a3m import A3mReader
from openfold3.core.data.io.sequence.template_alignment.base import (
    AlignmentErrorReason,
    AlignmentReader,
    AlignmentReadError,
    AlignmentReaderSettings,
    AlignmentSource,
    BaseReader,
    HitRow,
    QueryRow,
    sniff_template_alignment_format,
)
from openfold3.core.data.io.sequence.template_alignment.sqlite_chunks import (
    AlignmentStore,
    SqliteChunkReader,
    check_alignment_store,
)
from openfold3.core.data.io.sequence.template_alignment.sto_stride import (
    StoStrideReader,
)

__all__ = [
    "AlignmentErrorReason",
    "AlignmentReadError",
    "AlignmentReader",
    "AlignmentReaderSettings",
    "AlignmentSource",
    "AlignmentStore",
    "HitRow",
    "QueryRow",
    "check_alignment_store",
    "open_alignment_reader",
    "sniff_template_alignment_format",
]


def open_alignment_reader(
    source: AlignmentSource, *, settings: AlignmentReaderSettings
) -> BaseReader:
    """Opens the reader for a source.

    Raises:
        AlignmentReadError: ``UNSUPPORTED_SUFFIX`` for a file that is not
            ``.sto[.zst]``/``.a3m[.zst]``, or any error of the reader's open.
    """
    if source.kind == "sqlite":
        return SqliteChunkReader(source, settings=settings)
    name = source.path.name
    if name.endswith((".sto", ".sto.zst")):
        return StoStrideReader(source, settings=settings)
    if name.endswith((".a3m", ".a3m.zst")):
        return A3mReader(source, settings=settings)
    raise AlignmentReadError(
        AlignmentErrorReason.UNSUPPORTED_SUFFIX,
        f"{source.path}: unsupported template alignment file; expected one of .sto, "
        ".sto.zst, .a3m, .a3m.zst",
    )
