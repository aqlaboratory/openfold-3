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

import unittest

import torch

from openfold3.core.metrics.confidence import (
    get_bin_centers,
    probs_to_expected_error,
)
from openfold3.core.metrics.sample_ranking import (
    compute_chain_pair_iptm,
    compute_chain_ptm,
    compute_has_clash,
    compute_ptm,
    full_complex_sample_ranking_metric,
)
from openfold3.projects.of3_all_atom.project_entry import OF3ProjectEntry


class TestConfidenceMetrics(unittest.TestCase):
    def test_get_bin_centers_basic(self):
        # 0..1 split into 5 bins
        centers = get_bin_centers(0.0, 1.0, 5, device="cpu", dtype=torch.float32)
        expected = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9])
        self.assertTrue(torch.allclose(centers, expected, atol=1e-6))

    def test_probs_to_expected_error_uniform(self):
        # Uniform distribution across bins should give the midpoint (0.5) for [0,1]
        no_bins = 10
        probs = torch.ones(no_bins) / no_bins
        actual_error = torch.tensor(0.5)
        expected_error = probs_to_expected_error(probs, 0.0, 1.0, no_bins)
        self.assertTrue(torch.allclose(expected_error, actual_error))

    def test_shape(self):
        batch_size, num_samples, n_atom = 1, 5, 16
        proj_entry = OF3ProjectEntry()
        config = proj_entry.get_model_config_with_presets()
        logits = torch.randn(
            (batch_size, num_samples, n_atom, config.confidence.plddt.no_bins)
        )
        probs = torch.softmax(logits, dim=-1)
        error = probs_to_expected_error(probs, **config.confidence.plddt)
        self.assertTrue(error.shape == (batch_size, num_samples, n_atom))

    def test_compute_has_clash_basic_abs_and_per_sample(self):
        """
        Two chains (non-contiguous asym ids).
        Sample 0: many close inter-chain pairs -> clash=1.
        Sample 1: far apart -> clash=0.
        """
        num_samples = 2
        asym_id = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)  # [N_atom]
        is_polymer = torch.ones_like(asym_id, dtype=torch.bool)  # all polymer
        atom_mask = torch.ones_like(asym_id, dtype=torch.bool)

        # positions: [S, N, 3]
        pos = torch.zeros(num_samples, asym_id.numel(), 3, dtype=torch.float32)

        # Sample 0: chain 20 atoms close (< threshold) to first two atoms of chain 10
        # place chain 10 atoms
        pos[0, 0] = torch.tensor([0.0, 0.0, 0.0])
        pos[0, 1] = torch.tensor([5.0, 0.0, 0.0])
        pos[0, 2] = torch.tensor([10.0, 0.0, 0.0])
        pos[0, 3] = torch.tensor([0.5, 0.0, 0.0])  # close to atom 0
        pos[0, 4] = torch.tensor([5.5, 0.0, 0.0])  # close to atom 1
        pos[0, 5] = torch.tensor([50.0, 0.0, 0.0])  # far

        # Sample 1: move chain 20 far away (no clashes)
        pos[1, 0] = torch.tensor([0.0, 0.0, 0.0])
        pos[1, 1] = torch.tensor([5.0, 0.0, 0.0])
        pos[1, 2] = torch.tensor([10.0, 0.0, 0.0])
        pos[1, 3] = torch.tensor([100.0, 0.0, 0.0])
        pos[1, 4] = torch.tensor([105.0, 0.0, 0.0])
        pos[1, 5] = torch.tensor([110.0, 0.0, 0.0])

        has_clash = compute_has_clash(
            asym_id=asym_id,
            atom_positions_predicted=pos,
            atom_mask=atom_mask,
            is_polymer=is_polymer,
            threshold=1.1,
            violation_abs=1,
            violation_frac=0.5,
        )
        self.assertTrue(torch.allclose(has_clash, torch.tensor([1.0, 0.0])))

        has_clash = compute_has_clash(
            asym_id=asym_id,
            atom_positions_predicted=pos,
            atom_mask=atom_mask,
            is_polymer=is_polymer,
            threshold=1.1,
            violation_abs=2,
            violation_frac=0.5,
        )
        self.assertTrue(torch.allclose(has_clash, torch.tensor([1.0, 0.0])))

    def test_compute_has_clash_ignores_nonpolymer(self):
        """
        Inter-chain close contacts from a non-polymer chain should not trigger clashes.
        """
        asym_id = torch.tensor([3, 3, 7, 7], dtype=torch.long)  # two chains
        # mark chain 7 as non-polymer
        is_polymer = torch.tensor([True, True, False, False], dtype=torch.bool)
        atom_mask = torch.ones(4, dtype=torch.bool)

        pos = torch.zeros(1, 4, 3, dtype=torch.float32)
        # put chain 3 and chain 7 close — but chain 7 is non-polymer
        pos[0, 0] = torch.tensor([0.0, 0.0, 0.0])
        pos[0, 1] = torch.tensor([2.0, 0.0, 0.0])
        pos[0, 2] = torch.tensor([0.5, 0.0, 0.0])  # non-polymer
        pos[0, 3] = torch.tensor([2.5, 0.0, 0.0])  # non-polymer

        has_clash = compute_has_clash(
            asym_id=asym_id,
            atom_positions_predicted=pos,
            atom_mask=atom_mask,
            is_polymer=is_polymer,
            threshold=1.1,
            violation_abs=1,
            violation_frac=0.5,
        )
        # Expect no clash because only polymer-polymer chain pairs should be checked
        self.assertTrue(torch.allclose(has_clash, torch.tensor([0.0])))

    def _make_two_bin_weights(self, N_d: int, bin_min=0.0, bin_max=2.0, no_bins=2):
        # Helper: compute the two bin weights exactly like compute_ptm
        bin_centers = get_bin_centers(
            bin_min, bin_max, no_bins, device="cpu", dtype=torch.float32
        )
        N_eff = max(N_d, 19)
        d0 = 1.24 * (N_eff - 15.0) ** (1.0 / 3.0) - 1.8
        w = 1.0 / (1.0 + (bin_centers / d0) ** 2)
        return w  # [no_bins]

    def test_compute_ptm_has_frame_exclusion_ipTM(self):
        """
        ipTM outer-max must ignore tokens with has_frame=False (per-sample).
        We craft pairs so token 1 would have the highest ipTM, then mask it out and
        expect the next-highest (token 2) to win.
        """
        S, N, B = 1, 3, 2
        # Non-contiguous chain ids: [10, 20, 10]
        asym_id = torch.tensor([10, 20, 10])
        token_mask = torch.ones(N, dtype=torch.bool)
        has_frame = torch.tensor([[True, False, True]])  # token 1 invalid

        # Build logits [S, N, N, B]; set per-(i,j) bin preference
        logits = torch.zeros(S, N, N, B)
        # We'll use bin_min=0, bin_max=2, no_bins=2  -> bin centers [0.5, 1.5]
        # Make inter-chain (1,0) and (1,2) strongly favor bin0 (high weight)
        logits[0, 1, 0, 0] = 8.0
        logits[0, 1, 0, 1] = -8.0
        logits[0, 1, 2, 0] = 8.0
        logits[0, 1, 2, 1] = -8.0
        # Make (0,1) low-weight (bin1)
        logits[0, 0, 1, 1] = 8.0
        logits[0, 0, 1, 0] = -8.0
        # Make (2,1) high-weight (bin0)
        logits[0, 2, 1, 0] = 8.0
        logits[0, 2, 1, 1] = -8.0
        # Everything else irrelevant

        # Compute ipTM over all tokens (mask_i = all True)
        iptm = compute_ptm(
            logits=logits,
            has_frame=has_frame,
            bin_min=0.0,
            bin_max=2.0,
            no_bins=2,
            mask_i=token_mask,
            asym_id=asym_id,
            interface=True,
        )  # [S]

        # Expected: token 1 would be max, but it's masked out -> token 2 wins.
        w = self._make_two_bin_weights(N_d=3, bin_min=0.0, bin_max=2.0, no_bins=2)
        expected = w[0]  # bin0 (high-weight) used by (2,1)
        self.assertTrue(torch.allclose(iptm, expected.expand_as(iptm)))

    def _ranking_inputs(self, asym_id: torch.Tensor, num_samples: int = 2):
        """RNA-only toy complex: no disorder term, atoms far apart (no clash)."""
        N = asym_id.shape[0]
        no_bins = 64
        gen = torch.Generator().manual_seed(0)
        batch = {
            "num_atoms_per_token": torch.ones(N, dtype=torch.long),
            "atom_mask": torch.ones(N),
            "token_mask": torch.ones(N),
            "asym_id": asym_id,
            "is_protein": torch.zeros(N, dtype=torch.bool),
            "is_rna": torch.ones(N, dtype=torch.bool),
            "is_dna": torch.zeros(N, dtype=torch.bool),
        }
        output = {
            "atom_positions_predicted": torch.arange(num_samples * N * 3)
            .float()
            .reshape(num_samples, N, 3)
            * 10.0,
            "pae_logits": torch.randn(num_samples, N, N, no_bins, generator=gen),
        }
        has_frame = torch.ones(num_samples, N, dtype=torch.bool)
        ptm_kwargs = {"bin_min": 0, "bin_max": 32, "no_bins": no_bins}
        return batch, output, has_frame, ptm_kwargs

    def test_sample_ranking_single_chain_uses_ptm(self):
        # One chain: ipTM is 0 and must not drag the score down to 0.2 * pTM.
        batch, output, has_frame, ptm_kwargs = self._ranking_inputs(
            torch.ones(20, dtype=torch.long)
        )
        scores = full_complex_sample_ranking_metric(
            batch=batch, output=output, has_frame=has_frame, **ptm_kwargs
        )
        assert torch.all(scores["has_clash"] == 0)
        assert torch.all(scores["disorder"] == 0)
        assert torch.allclose(scores["sample_ranking_score"], scores["ptm"], atol=1e-6)

    def test_sample_ranking_multi_chain_uses_iptm(self):
        asym_id = torch.cat([torch.ones(10), 2 * torch.ones(10)]).long()
        batch, output, has_frame, ptm_kwargs = self._ranking_inputs(asym_id)
        scores = full_complex_sample_ranking_metric(
            batch=batch, output=output, has_frame=has_frame, **ptm_kwargs
        )
        expected = 0.8 * scores["iptm"] + 0.2 * scores["ptm"]
        assert torch.allclose(scores["sample_ranking_score"], expected, atol=1e-6)

    def test_compute_chain_ptm_ignores_padded_tokens(self):
        # 2 real chains (asym_id 1 and 2) followed by padded tokens (asym_id 0, mask 0).
        asym_id = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)
        batch, output, has_frame, ptm_kwargs = self._ranking_inputs(asym_id)

        unpadded = compute_chain_ptm(
            batch=batch, outputs=output, has_frame=has_frame, **ptm_kwargs
        )["chain_ptm"]

        pad = 3
        n_total = asym_id.numel() + pad
        S, _, _, B = output["pae_logits"].shape
        padded_logits = torch.zeros(S, n_total, n_total, B)
        padded_logits[:, : asym_id.numel(), : asym_id.numel(), :] = output["pae_logits"]
        padded_has_frame = torch.cat(
            [has_frame, torch.zeros(S, pad, dtype=torch.bool)], dim=-1
        )
        padded_batch = {
            "asym_id": torch.cat([asym_id, torch.zeros(pad, dtype=torch.long)]),
            "token_mask": torch.cat([torch.ones(asym_id.numel()), torch.zeros(pad)]),
        }

        padded = compute_chain_ptm(
            batch=padded_batch,
            outputs={"pae_logits": padded_logits},
            has_frame=padded_has_frame,
            **ptm_kwargs,
        )["chain_ptm"]

        assert set(padded.keys()) == {1, 2}
        for cid in (1, 2):
            assert torch.allclose(padded[cid], unpadded[cid], atol=1e-6)

    def test_compute_chain_pair_iptm_ignores_padded_tokens(self):
        # Padding tokens (asym_id 0, token_mask 0) must not create bogus chain pairs
        # or dilute bespoke_iptm for real chain pairs.
        asym_id = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)
        batch, output, has_frame, ptm_kwargs = self._ranking_inputs(asym_id)
        batch["is_ligand"] = torch.zeros(asym_id.numel(), dtype=torch.bool)

        unpadded = compute_chain_pair_iptm(
            batch=batch,
            logits=output["pae_logits"],
            has_frame=has_frame,
            **ptm_kwargs,
        )

        pad = 3
        n_total = asym_id.numel() + pad
        S, _, _, B = output["pae_logits"].shape
        padded_logits = torch.zeros(S, n_total, n_total, B)
        padded_logits[:, : asym_id.numel(), : asym_id.numel(), :] = output["pae_logits"]
        padded_has_frame = torch.cat(
            [has_frame, torch.zeros(S, pad, dtype=torch.bool)], dim=-1
        )
        padded_batch = {
            "asym_id": torch.cat([asym_id, torch.zeros(pad, dtype=torch.long)]),
            "token_mask": torch.cat([torch.ones(asym_id.numel()), torch.zeros(pad)]),
            "is_ligand": torch.zeros(n_total, dtype=torch.bool),
        }

        padded = compute_chain_pair_iptm(
            batch=padded_batch,
            logits=padded_logits,
            has_frame=padded_has_frame,
            **ptm_kwargs,
        )

        assert set(padded["chain_pair_iptm"].keys()) == {"(1,2)"}
        assert set(padded["bespoke_iptm"].keys()) == {"(1,2)"}
        assert torch.allclose(
            padded["chain_pair_iptm"]["(1,2)"],
            unpadded["chain_pair_iptm"]["(1,2)"],
            atol=1e-6,
        )
        assert torch.allclose(
            padded["bespoke_iptm"]["(1,2)"],
            unpadded["bespoke_iptm"]["(1,2)"],
            atol=1e-6,
        )

    def test_compute_chain_metrics_all_masked(self):
        S, N, B = 2, 4, 64
        batch = {
            "asym_id": torch.zeros(N, dtype=torch.long),
            "token_mask": torch.zeros(N),
            "is_ligand": torch.zeros(N, dtype=torch.bool),
        }
        logits = torch.zeros(S, N, N, B)
        has_frame = torch.zeros(S, N, dtype=torch.bool)
        ptm_kwargs = {"bin_min": 0, "bin_max": 32, "no_bins": B}

        ptm = compute_chain_ptm(
            batch=batch,
            outputs={"pae_logits": logits},
            has_frame=has_frame,
            **ptm_kwargs,
        )
        assert ptm["chain_ptm"] == {}

        pair = compute_chain_pair_iptm(
            batch=batch, logits=logits, has_frame=has_frame, **ptm_kwargs
        )
        assert pair["chain_pair_iptm"] == {}
        assert pair["bespoke_iptm"] == {}

    def test_compute_chain_pair_iptm_single_chain_padded_is_empty(self):
        # A padded single chain must not pair with padding asym_id 0.
        asym_id = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.long)
        token_mask = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.float32)
        batch = {
            "asym_id": asym_id,
            "token_mask": token_mask,
            "is_ligand": torch.zeros(6, dtype=torch.bool),
        }
        logits = torch.zeros(1, 6, 6, 64)
        has_frame = torch.tensor([[True, True, True, True, False, False]])
        pair = compute_chain_pair_iptm(
            batch=batch,
            logits=logits,
            has_frame=has_frame,
            bin_min=0,
            bin_max=32,
            no_bins=64,
        )
        assert pair["chain_pair_iptm"] == {}
        assert pair["bespoke_iptm"] == {}

    def test_compute_has_clash_ignores_masked_atoms_in_polymer_check(self):
        # A masked non-polymer atom sharing a polymer chain's asym_id must not
        # drop that chain from clash detection.
        asym_id = torch.tensor([1, 1, 1, 2, 2], dtype=torch.long)
        is_polymer = torch.tensor([True, True, False, True, True], dtype=torch.bool)
        atom_mask = torch.tensor([True, True, False, True, True], dtype=torch.bool)
        pos = torch.zeros(1, 5, 3, dtype=torch.float32)
        pos[0, 0] = torch.tensor([0.0, 0.0, 0.0])
        pos[0, 1] = torch.tensor([5.0, 0.0, 0.0])
        pos[0, 2] = torch.tensor([50.0, 0.0, 0.0])
        pos[0, 3] = torch.tensor([0.5, 0.0, 0.0])
        pos[0, 4] = torch.tensor([5.5, 0.0, 0.0])

        has_clash = compute_has_clash(
            asym_id=asym_id,
            atom_positions_predicted=pos,
            atom_mask=atom_mask,
            is_polymer=is_polymer,
            threshold=1.1,
            violation_abs=1,
            violation_frac=0.5,
        )
        assert torch.allclose(has_clash, torch.tensor([1.0]))

    def test_compute_ptm_all_masked_returns_zeros(self):
        S, N, B = 2, 4, 64
        logits = torch.randn(S, N, N, B)
        has_frame = torch.ones(S, N, dtype=torch.bool)
        mask_i = torch.zeros(N, dtype=torch.bool)
        asym_id = torch.tensor([1, 1, 2, 2], dtype=torch.long)

        for interface in (False, True):
            score = compute_ptm(
                logits=logits,
                has_frame=has_frame,
                bin_min=0,
                bin_max=32,
                no_bins=B,
                mask_i=mask_i,
                asym_id=asym_id,
                interface=interface,
            )
            assert score.shape == (S,)
            assert score.dtype == logits.dtype
            assert torch.allclose(score, torch.zeros(S, dtype=logits.dtype))

    def test_compute_chain_pair_iptm_accepts_float_has_frame(self):
        asym_id = torch.tensor([1, 1, 1, 2, 2, 2], dtype=torch.long)
        batch, output, has_frame, ptm_kwargs = self._ranking_inputs(asym_id)
        batch["is_ligand"] = torch.zeros(asym_id.numel(), dtype=torch.bool)

        res_bool = compute_chain_pair_iptm(
            batch=batch,
            logits=output["pae_logits"],
            has_frame=has_frame,
            **ptm_kwargs,
        )
        res_float = compute_chain_pair_iptm(
            batch=batch,
            logits=output["pae_logits"],
            has_frame=has_frame.float(),
            **ptm_kwargs,
        )
        assert torch.allclose(
            res_bool["chain_pair_iptm"]["(1,2)"],
            res_float["chain_pair_iptm"]["(1,2)"],
            atol=1e-6,
        )
        assert torch.allclose(
            res_bool["bespoke_iptm"]["(1,2)"],
            res_float["bespoke_iptm"]["(1,2)"],
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
