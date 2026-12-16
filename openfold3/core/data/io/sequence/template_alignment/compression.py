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

"""zstd for template alignments, from the standard library only.

``compression.zstd`` is part of the standard library from Python 3.14. It is imported
lazily, so plain ``.sto``/``.a3m`` files can be read on older interpreters; opening a
``.zst`` file there raises ``AlignmentReadError(ZSTD_UNAVAILABLE)``.
"""

from __future__ import annotations

import importlib.util
import io
import os
from pathlib import Path
from types import ModuleType
from typing import BinaryIO

from openfold3.core.data.io.sequence.template_alignment.base import (
    AlignmentErrorReason,
    AlignmentReadError,
)

_UNAVAILABLE = (
    "reading .zst template alignments requires Python >= 3.14 (compression.zstd)"
)


def zstd_available() -> bool:
    """Whether ``compression.zstd`` can be imported."""
    try:
        return importlib.util.find_spec("compression.zstd") is not None
    except ImportError:
        return False


def _zstd() -> ModuleType:
    if not zstd_available():
        raise AlignmentReadError(AlignmentErrorReason.ZSTD_UNAVAILABLE, _UNAVAILABLE)
    from compression import zstd  # novermin: guarded by zstd_available()

    return zstd


def is_zst(path: Path | str) -> bool:
    return Path(path).name.endswith(".zst")


def decompress_record(data: bytes) -> bytes:
    """Decompresses zstd data (one or more frames, with or without content size).

    Raises:
        AlignmentReadError: ``DECOMPRESS`` if the data is not valid zstd, or
            ``ZSTD_UNAVAILABLE``.
    """
    zstd = _zstd()
    try:
        return bytes(zstd.decompress(data))
    except zstd.ZstdError as e:
        raise AlignmentReadError(AlignmentErrorReason.DECOMPRESS, str(e)) from e


def compress_record(data: bytes) -> bytes:
    return bytes(_zstd().compress(data, level=3))


def read_maybe_zst(path: Path, fileobj: BinaryIO) -> bytes:
    """The content of ``fileobj`` (``path``, opened at its start), decompressed if
    the name ends in ``.zst``."""
    raw = fileobj.read()
    if not is_zst(path) or not raw:
        # An empty file has no content, compressed or not
        return raw
    return decompress_record(raw)


def stream_errors() -> tuple[type[Exception], ...]:
    """What reading a decompressing stream raises for corrupt (``ZstdError``) or
    truncated (``EOFError``) data."""
    if not zstd_available():
        return (EOFError,)
    from compression import zstd  # novermin: guarded by zstd_available()

    return (zstd.ZstdError, EOFError)


def open_maybe_zst_stream(path: Path, fileobj: BinaryIO) -> BinaryIO:
    """A buffered stream of the content of ``fileobj`` (``path``, opened unbuffered
    at its start), decompressed if the name ends in ``.zst``. The caller closes
    ``fileobj`` too: the ``.zst`` stream leaves it open."""
    if not is_zst(path) or os.fstat(fileobj.fileno()).st_size == 0:
        # An empty file has no content, compressed or not
        return io.BufferedReader(fileobj)  # type: ignore[type-var]
    try:
        zstd = _zstd()
    except AlignmentReadError:
        fileobj.close()
        raise
    stream: BinaryIO = zstd.ZstdFile(fileobj, "rb")
    return stream
