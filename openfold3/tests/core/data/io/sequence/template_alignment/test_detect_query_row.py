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

"""Query-row classification, the hit-row grammar and the row rules."""

import pytest

from openfold3.core.data.io.sequence.template_alignment.base import (
    detect_query_row,
    hit_grammar_matches,
)


@pytest.mark.parametrize(
    "name, description, expected",
    [
        ("7bv2_A", "", True),
        ("1abc_A", "mol:protein length:10", True),
        ("6l06_A/15-267", "[subseq from] mol:protein length:267 X", False),
        # A range suffix makes the row a hit, even if the description does not parse
        ("query/1-165", "", False),
    ],
)
def test_detect_query_row(name, description, expected):
    header = f"{name} {description}".strip()
    assert detect_query_row(name, header) is expected


@pytest.mark.parametrize(
    "name, description, expected",
    [
        ("1jtm_A/160-178", "[subseq from] mol:protein length:178  LYSOZYME", True),
        # The length: token is optional
        ("1abc_A/1-10", "mol:protein", True),
        ("1abc_A/1-10", "", True),
        ("1abc_A", "length:10", False),
        ("1ABC_A/1-10", "length:10", False),
    ],
)
def test_hit_grammar(name, description, expected):
    assert hit_grammar_matches(name, description) is expected
