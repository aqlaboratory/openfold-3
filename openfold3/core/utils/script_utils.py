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

import logging
import platform
import resource
from pathlib import Path

logger = logging.getLogger(__name__)

#: Format of the handlers ``configure_logging`` adds; that of ``logging.basicConfig``
LOG_FORMAT = logging.BASIC_FORMAT


def configure_logging(
    level: int | str | None = None, log_file: Path | None = None
) -> None:
    """Sets the root logger's level and makes sure its records are shown.

    Adds a stderr handler if the root logger has none, and a handler writing to
    ``log_file`` (truncated) if given and not already added. Unlike
    ``logging.basicConfig``, which does nothing once the root logger has a handler,
    a given level is always set, so a log level from the config takes effect
    whatever was configured before. The handlers have no level of their own: the
    root logger's level decides.

    Args:
        level: A ``logging`` level, or its name in any case (e.g. ``"debug"``); None
            keeps the root logger's level.
        log_file: A file to write the log to as well.
    """
    root = logging.getLogger()
    if level is not None:
        root.setLevel(level.upper() if isinstance(level, str) else level)
    if not root.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        root.addHandler(stream_handler)
    if log_file is not None:
        log_file = Path(log_file).resolve()
        if not any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file
            for h in root.handlers
        ):
            file_handler = logging.FileHandler(log_file, mode="w")
            file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
            root.addHandler(file_handler)


def set_ulimits():
    """Set ulimits for the process"""

    # TODO: Do this for now since this may fail on non-Linux systems,
    #  i.e. when running unit tests locally on a macOS machine.
    if platform.system() != "Linux":
        logger.info(
            f"Operating system is {platform.system()}, not Linux. "
            f"Skipping ulimit adjustments."
        )
        return

    # Set the maximum number of open files to a high value
    # This is more than is needed,
    no_file_limit = 32768

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)

    if no_file_limit > hard:
        logger.warning(
            f"RLIMIT_NOFILE hard limit {hard} is less than the desired limit "
            f"{no_file_limit}. Lower the number of dataloader workers if issues arise."
        )
        no_file_limit = hard

    if soft < no_file_limit:
        logger.info(f"Setting RLIMIT_NOFILE to {no_file_limit} (was {soft})")
        resource.setrlimit(resource.RLIMIT_NOFILE, (no_file_limit, hard))

    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    logger.info(f"Setting RLIMIT_STACK to {hard} (was {soft})")
    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
