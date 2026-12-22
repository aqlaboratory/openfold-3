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

import logging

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
    hit_grammar_matches,
)
from openfold3.core.data.io.sequence.template_alignment.sqlite_chunks import (
    AlignmentStore,
    SqliteChunkReader,
    check_alignment_store,
)
from openfold3.core.data.io.sequence.template_alignment.sto_stride import (
    StoStrideReader,
)

logger = logging.getLogger(__name__)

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


# ---------------------------------------------------------------------------
# Format check for user-supplied alignments
# ---------------------------------------------------------------------------

# Hit rows the format check reads
_SNIFF_ROWS = 32

_FORMAT_MESSAGE = (
    "{path}: template alignments must be hmmsearch/hmmalign output against "
    "pdb_seqres: hit names 'pdbid_chain/start-end' (author chain ID, 1-based span in "
    "the chain's sequence), and for .sto a '#=GC RF' line with '#=GS ... DE' lines "
    "in row order. See docs/source/template_how_to.md. ({reason})"
)


_NO_QUERY_ROW_MESSAGE = (
    "{path}: the template alignment has no query row, so its match columns are "
    "taken to be the query chain's residues without a check; an alignment built "
    "against another sequence gives wrong templates. hmmsearch output has no query "
    "row: add the query as the first row (e.g. with hmmalign) to have it checked."
)


_COLUMN_COUNT_MESSAGE = (
    "{path}: the template alignment has {n_columns} match columns, but the query "
    "chain has {n_query} residues. The rows are not aligned to this query: they are "
    "unaligned, or the alignment was built against another sequence. Rows are not "
    "realigned to the query; align the hits to it with hmmsearch/hmmalign, or provide "
    "an .m8 hit table. See docs/source/template_how_to.md."
)


def sniff_template_alignment_format(
    source: AlignmentSource,
    *,
    settings: AlignmentReaderSettings,
    query_sequence: str | None = None,
) -> None:
    """Checks that a user-supplied alignment has the expected format and, given the
    query chain's sequence, one match column per query residue.

    Reads the first ``_SNIFF_ROWS`` hit rows. An empty file passes; rows with a
    defect are skipped (the filter drops them one by one). Logs a warning for an
    alignment with hit rows but no query row, whose match columns cannot be checked
    against the query.

    Raises:
        ValueError: if the file cannot be opened, ends early within these rows, one
            of them does not have the hit form, or the number of match columns is
            not the length of ``query_sequence``.
    """
    try:
        with open_alignment_reader(source, settings=settings) as reader:
            rows = reader.read(_SNIFF_ROWS)
            truncated_at = reader.truncated_at
            query = reader.query
            n_columns = reader.n_match_columns
    except AlignmentReadError as e:
        raise ValueError(_FORMAT_MESSAGE.format(path=source.path, reason=e)) from e

    if truncated_at is not None and truncated_at <= _SNIFF_ROWS:
        reason = (
            f"rows end at hit row {truncated_at}: a row is missing from a block, "
            "named differently across blocks, or its '#=GS' line is out of order"
        )
        raise ValueError(_FORMAT_MESSAGE.format(path=source.path, reason=reason))
    for row in rows:
        if row.defect is None and not hit_grammar_matches(row.name, row.description):
            header = f"{row.name} {row.description}".strip()
            reason = f"hit row {row.row_index} {header!r} has no hit form"
            raise ValueError(_FORMAT_MESSAGE.format(path=source.path, reason=reason))
    if rows and query_sequence is not None and n_columns != len(query_sequence):
        raise ValueError(
            _COLUMN_COUNT_MESSAGE.format(
                path=source.path, n_columns=n_columns, n_query=len(query_sequence)
            )
        )
    if query is None and rows:
        logger.warning(_NO_QUERY_ROW_MESSAGE.format(path=source.path))
