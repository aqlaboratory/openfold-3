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

"""The log level of the config takes effect (``configure_logging``)."""

import logging
import subprocess
import sys

from openfold3.core.utils.script_utils import configure_logging


def test_import_leaves_the_root_logger_alone():
    """Importing the module configures no handler: one added at import made every
    later ``logging.basicConfig`` a no-op, so the configured log level was ignored."""
    code = (
        "import logging\n"
        "import openfold3.core.utils.script_utils\n"
        "assert logging.getLogger().handlers == [], logging.getLogger().handlers\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_level_is_set_when_the_root_logger_already_has_a_handler():
    root = logging.getLogger()
    root.addHandler(logging.NullHandler())
    root.setLevel(logging.WARNING)

    configure_logging("debug")

    assert root.level == logging.DEBUG
    assert logging.getLogger("openfold3.anything").isEnabledFor(logging.DEBUG)


def test_none_keeps_the_level():
    root = logging.getLogger()
    root.setLevel(logging.ERROR)

    configure_logging(None)

    assert root.level == logging.ERROR
    assert root.handlers


def test_log_file_gets_the_records_once(tmp_path):
    log_file = tmp_path / "console_logs.log"

    configure_logging("debug", log_file=log_file)
    configure_logging("debug", log_file=log_file)
    logging.getLogger("openfold3.test").debug("a debug record")
    for handler in logging.getLogger().handlers:
        handler.flush()

    assert log_file.read_text().count("a debug record") == 1
