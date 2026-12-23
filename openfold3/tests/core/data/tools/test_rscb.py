"""Tests for the RCSB GraphQL API helpers in ``openfold3.core.data.tools.rscb``.

Tests marked ``@pytest.mark.vcr`` use *pytest-recording* (vcrpy) to replay
HTTP responses from YAML cassettes stored alongside this file in
``cassettes/``.

Generating cassettes for the first time::

    pytest openfold3/tests/core/data/tools/test_rscb.py --vcr-record=all

Re-recording after RCSB schema changes or new test methods::

    pytest openfold3/tests/core/data/tools/test_rscb.py --vcr-record=new_episodes

In CI the cassettes are replayed without network access (the default
``--vcr-record=none`` mode).
"""

import pytest

from openfold3.core.data.tools.rscb import get_model_ranking_fit


class TestGetModelRankingFit:
    """Tests for get_model_ranking_fit (recorded RCSB responses)."""

    @pytest.mark.vcr
    def test_entry_with_ligands(self):
        """4PQX has ligands with ranking_model_fit scores."""
        result = get_model_ranking_fit("4pqx")

        assert isinstance(result, dict)
        assert len(result) > 0
        for rcsb_id, score in result.items():
            assert rcsb_id.startswith("4PQX.")
            assert isinstance(score, (int, float))

    @pytest.mark.vcr
    def test_entry_without_ligands(self):
        """1RNB (protein-only) returns empty dict."""
        result = get_model_ranking_fit("1rnb")

        assert result == {}

    @pytest.mark.vcr
    def test_nonexistent_entry(self):
        """Invalid PDB ID returns empty dict without raising."""
        result = get_model_ranking_fit("0000")

        assert result == {}
