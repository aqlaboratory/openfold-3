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

"""Prints the contents of a template metadata index in readable form.

A template metadata index is a single-table SQLite file whose records are packed
binary (see ``openfold3/core/data/io/structure/template_metadata.py``), so a plain
``sqlite3`` dump shows only opaque blobs. This script decodes them with the same
``decode_record`` the template pipeline uses. It works on the global index written
by ``build_template_metadata.py`` and on the run-local
``template_metadata.sqlite`` an inference run writes to its template output
directory.

For each record it prints the PDB ID, the author and label chain IDs, the release
date, the entity and molecule type, whether a structure array and an mmCIF file were
available when the record was written, and the full chain sequence, with residues
that have no coordinates in lowercase. It also checks that every record has its
label pointer and every label pointer leads back to its record.

Examples:
    # The meta row and a summary
    python scripts/data_preprocessing/dump_template_metadata.py \\
        <template_output_directory>/template_metadata.sqlite --summary

    # The records of two entries, with the path of each chain's structure array
    python scripts/data_preprocessing/dump_template_metadata.py \\
        <template_output_directory>/template_metadata.sqlite 1abc 2xyz \\
        --array-directory <template_output_directory>/template_structure_arrays

    # Every record, one JSON object per line
    python scripts/data_preprocessing/dump_template_metadata.py \\
        template_metadata.2026-10-15.sqlite --json
"""

import contextlib
import dataclasses
import json
import sqlite3
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

import click

from openfold3.core.data.io.structure.template_metadata import (
    AUTHOR_KEY_PREFIX,
    LABEL_KEY_PREFIX,
    SQLiteTemplateMetadataIndex,
    TemplateChainMetadata,
    TemplateMetadataVersionError,
    decode_record,
)
from openfold3.core.data.resources.residues import MoleculeType


@dataclasses.dataclass(frozen=True)
class LabelPointer:
    """An ``l/{pdb}/{label}`` row: the author chain ID of a label chain."""

    pdb_id: str
    label_chain_id: str
    auth_chain_id: str


def _prefix_range(prefix: str) -> tuple[str, str]:
    """Bounds ``[low, high)`` of the keys that start with ``prefix``, which ends in
    ``/`` (the character after ``/`` is ``0``)."""
    assert prefix.endswith("/")
    return prefix, prefix[:-1] + "0"


def _connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{quote(str(path.resolve()))}?mode=ro", uri=True)


def _rows(
    conn: sqlite3.Connection, prefix: str, pdb_ids: list[str]
) -> Iterator[tuple[str, bytes]]:
    """The ``(key, data)`` rows under ``prefix``, in key order; only those of
    ``pdb_ids`` if any are given."""
    prefixes = [f"{prefix}{p}/" for p in pdb_ids] if pdb_ids else [prefix]
    for p in prefixes:
        low, high = _prefix_range(p)
        yield from conn.execute(
            "SELECT key, data FROM kv WHERE key >= ? AND key < ? ORDER BY key",
            (low, high),
        )


def iter_records(
    conn: sqlite3.Connection, pdb_ids: list[str]
) -> Iterator[TemplateChainMetadata]:
    """The decoded ``a/`` records."""
    for key, data in _rows(conn, AUTHOR_KEY_PREFIX, pdb_ids):
        pdb_id, auth = key[len(AUTHOR_KEY_PREFIX) :].split("/", 1)
        yield decode_record(pdb_id, auth, bytes(data))


def iter_label_pointers(
    conn: sqlite3.Connection, pdb_ids: list[str]
) -> Iterator[LabelPointer]:
    """The ``l/`` pointer rows."""
    for key, data in _rows(conn, LABEL_KEY_PREFIX, pdb_ids):
        pdb_id, label = key[len(LABEL_KEY_PREFIX) :].split("/", 1)
        yield LabelPointer(pdb_id, label, bytes(data).decode("ascii"))


def masked_sequence(md: TemplateChainMetadata) -> str:
    """The chain sequence, with residues that have no coordinates in lowercase."""
    return "".join(
        letter if resolved else letter.lower()
        for letter, resolved in zip(md.sequence, md.resolved, strict=True)
    )


def array_path(directory: Path, md: TemplateChainMetadata) -> Path:
    """Where the template pipeline looks for a chain's structure array."""
    return directory / md.pdb_id / f"{md.pdb_id}_{md.label_chain_id}.npz"


def record_dict(md: TemplateChainMetadata, array_directory: Path | None) -> dict:
    """A record as JSON-serialisable fields."""
    out: dict[str, Any] = {
        "pdb_id": md.pdb_id,
        "auth_chain_id": md.auth_chain_id,
        "label_chain_id": md.label_chain_id,
        "release_date": md.release_date.isoformat(),
        "entity_id": md.entity_id,
        "molecule_type": MoleculeType(md.molecule_type).name,
        "has_array": md.has_array,
        "has_mmcif": md.has_mmcif,
        "n_res": md.n_res,
        "n_resolved": int(md.resolved.sum()),
        "sequence": md.sequence,
        "resolved_sequence": masked_sequence(md),
    }
    if array_directory is not None:
        path = array_path(array_directory, md)
        out["array_path"] = str(path)
        out["array_exists"] = path.is_file()
    return out


def format_record(md: TemplateChainMetadata, array_directory: Path | None) -> str:
    """A record as indented text."""
    d = record_dict(md, array_directory)
    flags = ", ".join(f for f in ("has_array", "has_mmcif") if d[f]) or "none"
    lines = [
        f"{md.pdb_id}  auth {md.auth_chain_id!r}  label {md.label_chain_id!r}",
        f"  released {d['release_date']}, entity {md.entity_id}, "
        f"{d['molecule_type']}, flags: {flags}",
        f"  {md.n_res} residues, {d['n_resolved']} resolved "
        "(lowercase: no coordinates)",
        f"  {d['resolved_sequence']}",
    ]
    if array_directory is not None:
        exists = "found" if d["array_exists"] else "MISSING"
        lines.append(f"  array: {d['array_path']} ({exists})")
    return "\n".join(lines)


def check_pointers(
    records: list[TemplateChainMetadata], pointers: list[LabelPointer]
) -> list[str]:
    """Inconsistencies between the ``a/`` records and the ``l/`` pointers."""
    by_author = {(r.pdb_id, r.auth_chain_id): r for r in records}
    pointer_of = {(p.pdb_id, p.label_chain_id): p for p in pointers}
    problems = []
    for p in pointers:
        record = by_author.get((p.pdb_id, p.auth_chain_id))
        if record is None:
            problems.append(
                f"l/{p.pdb_id}/{p.label_chain_id} points to auth chain "
                f"{p.auth_chain_id!r}, which has no record"
            )
        elif record.label_chain_id != p.label_chain_id:
            problems.append(
                f"l/{p.pdb_id}/{p.label_chain_id} points to auth chain "
                f"{p.auth_chain_id!r}, whose record has label "
                f"{record.label_chain_id!r}"
            )
    for r in records:
        if (r.pdb_id, r.label_chain_id) not in pointer_of:
            problems.append(
                f"a/{r.pdb_id}/{r.auth_chain_id} (label {r.label_chain_id!r}) has no "
                "label pointer"
            )
    return problems


@click.command()
@click.argument(
    "index_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.argument("pdb_ids", nargs=-1)
@click.option(
    "--array-directory",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help=(
        "Structure array directory of the index (for a run-local index, the run's "
        "template_structure_arrays/). Prints each chain's array path and whether it "
        "exists."
    ),
)
@click.option(
    "--summary",
    is_flag=True,
    help="Print the meta row and the row counts only, no records.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print one JSON object per record (no header), for further processing.",
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    default=None,
    help="Print at most this many records.",
)
def main(
    index_path: Path,
    pdb_ids: tuple[str, ...],
    array_directory: Path | None,
    summary: bool,
    as_json: bool,
    limit: int | None,
) -> None:
    """Prints the records of the template metadata index INDEX_PATH, or only those of
    the given PDB_IDS."""
    ids = [p.lower() for p in pdb_ids]
    index = SQLiteTemplateMetadataIndex(index_path)
    try:
        info = index.info
        letters = index.letters
    except TemplateMetadataVersionError as e:
        raise click.ClickException(str(e)) from e
    finally:
        index.close()

    with contextlib.closing(_connect(index_path)) as conn:
        records = list(iter_records(conn, ids))
        pointers = list(iter_label_pointers(conn, ids))

    shown = records if limit is None else records[:limit]
    if as_json:
        for md in shown:
            click.echo(json.dumps(record_dict(md, array_directory)))
        return

    click.echo(f"Index: {index_path}")
    meta = json.loads(info.to_json())
    kind = (
        "run-local (built at inference)"
        if info.snapshot_date is None
        else f"global (mirror snapshot {info.snapshot_date})"
    )
    click.echo(f"meta: {json.dumps(meta, sort_keys=True)}")
    click.echo(f"  -> {kind}")
    click.echo(f"letters: {len(letters)} components with a one-letter code (not X)")
    scope = f" for {', '.join(ids)}" if ids else ""
    click.echo(
        f"rows{scope}: {len(records)} records (a/), {len(pointers)} label pointers (l/)"
    )
    if ids:
        missing = sorted(set(ids) - {r.pdb_id for r in records})
        if missing:
            click.echo(f"no records for: {', '.join(missing)}")

    problems = check_pointers(records, pointers)
    for problem in problems:
        click.echo(f"INCONSISTENT: {problem}")

    if not summary:
        for md in shown:
            click.echo("")
            click.echo(format_record(md, array_directory))
        if len(shown) < len(records):
            click.echo(f"\n... {len(records) - len(shown)} more records (--limit)")

    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
