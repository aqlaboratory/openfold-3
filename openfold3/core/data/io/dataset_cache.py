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

"""IO functions to read and write metadata and dataset caches."""

import json
import math
import re
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal, TypeAlias

import lmdb

from openfold3.core.data.primitives.caches.format import (
    DATASET_CACHE_CLASS_REGISTRY,
    UNWRITTEN_CACHE_FIELDS,
)
from openfold3.core.data.resources.residues import MoleculeType

if TYPE_CHECKING:
    from openfold3.core.data.primitives.caches.format import DataCacheType


def _encode_datacache_types(obj: object) -> object:
    """Encoder for any non-standard types encountered in DataCache objects."""
    if isinstance(obj, float) and math.isnan(obj):
        return None
    elif isinstance(obj, date):
        return obj.isoformat()
    elif isinstance(obj, MoleculeType):
        return obj.name
    else:
        return obj


def format_nested_dict_for_json(data: dict) -> dict:
    """Encoder for any non-standard types encountered in DataCaches.

    For this function to work the datacache must be converted to a dict first. This is
    meant to be used before writing the datacache data to a JSON output.

    Args:
        data:
            The datacache data as a dictionary.

    Returns:
        The data dictionary with custom type encoding.
    """
    for item, value in data.items():
        if isinstance(value, dict):
            format_nested_dict_for_json(value)
        else:
            converted_obj = _encode_datacache_types(value)
            data[item] = converted_obj

    return data


def _drop_unwritten_fields(data: Any) -> Any:
    """Removes the UNWRITTEN_CACHE_FIELDS keys, whatever their value, at any depth."""
    if isinstance(data, dict):
        return {
            k: _drop_unwritten_fields(v)
            for k, v in data.items()
            if k not in UNWRITTEN_CACHE_FIELDS
        }
    if isinstance(data, list):
        return [_drop_unwritten_fields(v) for v in data]
    return data


def convert_dataclass_to_dict(dataclass: Any) -> dict:
    """Converts a dataclass into a dictionary.

    Note: this is intended to be a general function that can be called at any level
    of the DataCache dataclass hierarchy.

    Args:
        dataclass (Any):
            The dataclass to convert. If the dataclass is a DataCache, this function
            adds the "_type" attribute to the dictionary.

    Returns:
        dict:
            The datacache as a dictionary.
    """
    # TODO: reorganize cache format modules so that we can avoid circular import hacks
    from openfold3.core.data.primitives.caches.format import (
        DatasetCache,
        PreprocessingDataCache,
    )

    DataCacheType: TypeAlias = PreprocessingDataCache | DatasetCache

    datacache_dict = asdict(dataclass)

    # Fields the data pipeline no longer reads are not written
    datacache_dict = _drop_unwritten_fields(datacache_dict)

    # Remove private fields
    datacache_dict = {k: v for k, v in datacache_dict.items() if not k.startswith("_")}

    if isinstance(dataclass, DataCacheType):
        # Add type (which is not a field but an attribute) as the very first(!) key of
        # the dict
        datacache_dict = {"_type": dataclass._type, **datacache_dict}

    datacache_dict = format_nested_dict_for_json(datacache_dict)

    return datacache_dict


def write_datacache_to_json(datacache: "DataCacheType", output: Path | IO[str]) -> None:
    """Writes a DataCache dataclass to JSON.

    This ignores any private fields (those starting with an underscore) in the
    dataclass, and adds the specialized "_type" attribute which is necessary for
    reading the datacache back in.

    Args:
        datacache:
            DataCache dataclass to be written to JSON.
        output:
            Path to the output JSON file, or a writable text buffer.
    """
    datacache_dict = convert_dataclass_to_dict(datacache)

    if isinstance(output, Path):
        with open(output, "w") as f:
            json.dump(datacache_dict, f, indent=4, allow_nan=False)
    else:
        json.dump(datacache_dict, output, indent=4, allow_nan=False)


def _read_datacache_file(datacache_path: Path) -> "DataCacheType":
    """Loads a datacache from a json file"""
    with open(datacache_path) as f:
        next(f)
        second_line = next(f)

        # formatted like "name": "value"
        match = re.search(r'"_type":\s*"([^"]+)"', second_line)

        if match:
            dataset_cache_type = match.group(1)
        else:
            raise ValueError("Could not determine the type of the dataset cache.")

        # Infer which class to build
        dataset_cache_class = DATASET_CACHE_CLASS_REGISTRY.get(dataset_cache_type)
        if dataset_cache_class is None:
            raise ValueError(f"Unknown dataset cache type: {dataset_cache_type}")

    return dataset_cache_class.from_json(datacache_path)


def read_datacache(
    datacache_path: Path,
    str_encoding: Literal["utf-8", "pkl"] = "utf-8",
    structure_data_encoding: Literal["utf-8", "pkl"] = "pkl",
    reference_molecule_data_encoding: Literal["utf-8", "pkl"] = "pkl",
) -> "DataCacheType":
    """Reads a DataCache dataclass from a JSON file.

    Args:
        datacache_path:
            Path to the JSON file or LMDB directory containing the DataCache data.
        str_encoding (Literal["utf-8", "pkl"]):
            The encoding to use for the cache keys and _type and name values. Only used
            for LMDB reading.
        structure_data_encoding (Literal["utf-8", "pkl"]):
            The encoding to use for the structure_data values. The 'pkl' encoding saves
            the dataclasses directly, whereas 'utf-8' encoding requires re-creating the
            dataclasses. Only used for LMDB reading.
        reference_molecule_data_encoding (Literal["utf-8", "pkl"]):
            The encoding to use for the reference_molecule_data values.The 'pkl'
            encoding saves the dataclasses directly, whereas 'utf-8' encoding requires
            re-creating the dataclasses. Only used for LMDB reading.

    Returns:
        A fully instantiated DataCache of the appropriate type.
    """
    if not isinstance(datacache_path, Path):
        datacache_path = Path(datacache_path)

    # Determine the type of dataset cache first without reading the whole file
    if datacache_path.is_file():
        return _read_datacache_file(datacache_path)

    elif datacache_path.is_dir():
        # Assumed to be an lmdb dir
        with (
            lmdb.open(
                str(datacache_path), readonly=True, lock=False, subdir=True
            ) as lmdb_env,
            lmdb_env.begin() as txn,
        ):
            type_key = "_type".encode(str_encoding)
            dataset_cache_type = json.loads(txn.get(type_key).decode(str_encoding))

        if not dataset_cache_type:
            raise ValueError("No type found for this directory.")

        # Infer which class to build
        dataset_cache_class = DATASET_CACHE_CLASS_REGISTRY.get(dataset_cache_type)
        if dataset_cache_class is None:
            raise ValueError(f"Unknown dataset cache type: {dataset_cache_type}")

        dataset_cache = dataset_cache_class.from_lmdb(
            datacache_path,
            str_encoding=str_encoding,
            structure_data_encoding=structure_data_encoding,
            reference_molecule_data_encoding=reference_molecule_data_encoding,
        )
        return dataset_cache
    else:
        raise ValueError(f"Invalid datacache path: {datacache_path}")
