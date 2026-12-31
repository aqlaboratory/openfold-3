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

"""Parity, fallback, and caching tests for Triton CrossAttentionPairBias."""

import copy
import math

import pytest
import torch

import openfold3.tests.utils.compare_utils as compare_utils
from openfold3.core.kernels.triton.cross_attention import (
    is_triton_cross_attn_eligible,
)
from openfold3.core.model.layers.attention_pair_bias import CrossAttentionPairBias
from openfold3.core.model.layers.sequence_local_atom_attention import (
    AtomAttentionDecoder,
    AtomAttentionEncoder,
)
from openfold3.core.utils.atom_attention_block_utils import (
    build_atom_block_cache,
    convert_single_rep_to_blocks,
)
from openfold3.core.utils.precision_utils import matmul_precision
from openfold3.core.utils.tensor_utils import tensor_tree_map
from openfold3.tests.config import consts
from openfold3.tests.utils.data_utils import random_of3_features

C_ATOM_REF_ELEMENT = 119
C_ATOM_REF_CHARS = 256


def _stock_cross_attn(
    mod: CrossAttentionPairBias,
    a: torch.Tensor,
    z: torch.Tensor,
    s: torch.Tensor,
    mask: torch.Tensor,
    use_high_precision_attention: bool,
) -> torch.Tensor:
    """Exact unmodified stock PyTorch implementation of CrossAttentionPairBias."""
    from openfold3.core.utils.tensor_utils import permute_final_dims

    batch_dims = a.shape[:-2]
    n_atom, n_dim = a.shape[-2:]
    assert mod.n_query is not None and mod.n_key is not None
    a_q, a_k, pair_mask = convert_single_rep_to_blocks(
        ql=a, n_query=mod.n_query, n_key=mod.n_key, atom_mask=mask
    )
    assert pair_mask is not None
    if use_high_precision_attention or a.dtype == torch.float32:
        mask_bias = (mod.inf * (pair_mask.float() - 1))[..., None, :, :]
    elif a.dtype == torch.float16:
        mask_bias = (min(float(mod.inf), 60000.0) * (pair_mask - 1))[..., None, :, :]
    else:
        mask_bias = (mod.inf * (pair_mask - 1))[..., None, :, :]

    z_proj = permute_final_dims(mod.linear_z(z), [2, 0, 1])
    biases = [mask_bias, z_proj]

    s_q, s_k, _ = convert_single_rep_to_blocks(
        ql=s, n_query=mod.n_query, n_key=mod.n_key, atom_mask=mask
    )
    a_q = mod.layer_norm_a_q(a_q, s_q)
    a_k = mod.layer_norm_a_k(a_k, s_k)
    out = mod.mha(
        q_x=a_q,
        kv_x=a_k,
        biases=biases,
        use_high_precision=use_high_precision_attention,
    )
    out = out.reshape((*batch_dims, -1, n_dim))[..., :n_atom, :]
    return mod.sigmoid(mod.linear_ada_out(s)) * out


def _make_cross_attn_inputs(
    batch_dims: tuple[int, ...],
    n_atom: int,
    c_atom: int = 128,
    c_atom_pair: int = 16,
    n_query: int = 32,
    n_key: int = 128,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    shared_sample_dim: bool = True,
    masked_fraction: float = 0.0,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    num_blocks = math.ceil(n_atom / n_query)
    cond_batch = (
        (batch_dims[0], 1) if shared_sample_dim and len(batch_dims) == 2 else batch_dims
    )

    a = torch.randn((*batch_dims, n_atom, c_atom), generator=gen, dtype=dtype).to(
        device
    )
    s = torch.randn((*cond_batch, n_atom, c_atom), generator=gen, dtype=dtype).to(
        device
    )
    z = torch.randn(
        (*cond_batch, num_blocks, n_query, n_key, c_atom_pair),
        generator=gen,
        dtype=dtype,
    ).to(device)

    mask = torch.ones((*cond_batch, n_atom), dtype=dtype)
    if masked_fraction > 0.0:
        n_keep = max(1, int(round(n_atom * (1.0 - masked_fraction))))
        mask[..., n_keep:] = 0.0
    mask = mask.to(device)
    return a, z, s, mask


def _build_module(
    c_atom: int = 128,
    c_atom_pair: int = 16,
    c_hidden: int = 32,
    no_heads: int = 4,
    n_query: int = 32,
    n_key: int = 128,
    inf: float = 1e9,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> CrossAttentionPairBias:
    torch.manual_seed(0)
    mod = CrossAttentionPairBias(
        c_q=c_atom,
        c_k=c_atom,
        c_v=c_atom,
        c_s=c_atom,
        c_z=c_atom_pair,
        c_hidden=c_hidden,
        no_heads=no_heads,
        n_query=n_query,
        n_key=n_key,
        inf=inf,
    ).to(device=device, dtype=dtype)
    # Use non-zero output weights so gradients flow through the whole block.
    with torch.no_grad():
        for p in mod.parameters():
            if torch.all(p == 0):
                p.normal_(mean=0.0, std=0.02)
    return mod


def test_cpu_fallback_is_bitwise_identical_and_caches():
    """CPU execution skips Triton and matches stock PyTorch bit-for-bit."""
    mod = _build_module(device="cpu", dtype=torch.float32).eval()
    a, z, s, mask = _make_cross_attn_inputs(
        batch_dims=(1, 3), n_atom=75, masked_fraction=0.25, device="cpu"
    )
    assert not is_triton_cross_attn_eligible(a, 75, 32, 128, 32)

    cache = build_atom_block_cache(atom_mask=mask, n_query=32, n_key=128)
    s_q, s_k, _ = convert_single_rep_to_blocks(
        ql=s,
        n_query=32,
        n_key=128,
        atom_mask=mask,
        atom_block_cache=cache,
        compute_pair_mask=False,
    )
    pair_mask = cache.atom_mask_q[..., None] * cache.atom_mask_k[..., None, :]
    mask_bias = (mod.inf * (pair_mask.float() - 1))[..., None, :, :]

    with torch.no_grad():
        ref = _stock_cross_attn(mod, a, z, s, mask, use_high_precision_attention=True)
        out_uncached = mod(a, z, s, mask=mask, use_high_precision_attention=True)
        out_cached = mod(
            a,
            z,
            s,
            mask=mask,
            use_high_precision_attention=True,
            mask_bias=mask_bias,
            atom_block_cache=cache,
            s_blocks=(s_q, s_k),
        )

    assert torch.equal(out_uncached, ref)
    assert torch.equal(out_cached, ref)


@compare_utils.skip_unless_gpu_available()
@pytest.mark.parametrize("n_atom", [10, 17])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_tiny_input_negative_control_fallback_no_nans(n_atom: int, dtype: torch.dtype):
    """Negative Control #1: N_atom < n_query falls back cleanly with 0 NaNs."""
    mod = _build_module(device="cuda", dtype=dtype).eval()
    a, z, s, mask = _make_cross_attn_inputs(
        batch_dims=(1, 2),
        n_atom=n_atom,
        masked_fraction=0.5,
        dtype=dtype,
        device="cuda",
    )
    assert not is_triton_cross_attn_eligible(a, n_atom, 32, 128, 32)

    with torch.no_grad():
        out = mod(a, z, s, mask=mask, use_high_precision_attention=False)
        ref = _stock_cross_attn(mod, a, z, s, mask, use_high_precision_attention=False)

    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()
    assert torch.equal(out, ref)


@compare_utils.skip_unless_gpu_available()
@pytest.mark.parametrize("n_atom", [75, 128, 257, 590])
@pytest.mark.parametrize("batch_dims", [(1, 5), (2, 3), (2,)])
@pytest.mark.parametrize("masked_fraction", [0.0, 0.35])
@pytest.mark.parametrize("use_high_precision", [True, False])
def test_triton_infer_fp32_parity(
    n_atom: int,
    batch_dims: tuple[int, ...],
    masked_fraction: float,
    use_high_precision: bool,
):
    """FP32 IEEE forward parity in no-grad inference mode."""
    with matmul_precision("highest"):
        mod = _build_module(device="cuda", dtype=torch.float32).eval()
        a, z, s, mask = _make_cross_attn_inputs(
            batch_dims=batch_dims,
            n_atom=n_atom,
            masked_fraction=masked_fraction,
            dtype=torch.float32,
            device="cuda",
        )
        assert is_triton_cross_attn_eligible(a, n_atom, 32, 128, 32)

        with torch.no_grad():
            ref = _stock_cross_attn(
                mod, a, z, s, mask, use_high_precision_attention=use_high_precision
            )
            out = mod(
                a, z, s, mask=mask, use_high_precision_attention=use_high_precision
            )

        assert not torch.isnan(out).any()
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


@compare_utils.skip_unless_gpu_available()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_high_precision", [False, True])
def test_triton_infer_low_precision_parity(
    dtype: torch.dtype, use_high_precision: bool
):
    """BF16/FP16 forward parity including non-multiple N_atom and masking."""
    mod = _build_module(device="cuda", dtype=dtype).eval()
    a, z, s, mask = _make_cross_attn_inputs(
        batch_dims=(1, 5),
        n_atom=257,
        masked_fraction=0.3,
        dtype=dtype,
        device="cuda",
    )
    with torch.no_grad():
        ref = _stock_cross_attn(
            mod, a, z, s, mask, use_high_precision_attention=use_high_precision
        )
        out = mod(a, z, s, mask=mask, use_high_precision_attention=use_high_precision)

    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


@compare_utils.skip_unless_gpu_available()
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n_atom", [100, 257])
@pytest.mark.parametrize("s_dim", [1, 5, 48])
@pytest.mark.parametrize("masked_fraction", [0.0, 0.25])
def test_triton_backward_autograd_parity(
    dtype: torch.dtype, n_atom: int, s_dim: int, masked_fraction: float
):
    """Forward + backward autograd gradient parity including S=48 training."""
    with matmul_precision("highest"):
        mod_ref = _build_module(device="cuda", dtype=dtype).train()
        mod_tri = copy.deepcopy(mod_ref).train()

        a0, z0, s0, mask = _make_cross_attn_inputs(
            batch_dims=(1, s_dim),
            n_atom=n_atom,
            masked_fraction=masked_fraction,
            dtype=dtype,
            device="cuda",
        )

        a_ref = a0.clone().detach().requires_grad_(True)
        z_ref = z0.clone().detach().requires_grad_(True)
        s_ref = s0.clone().detach().requires_grad_(True)
        out_ref = _stock_cross_attn(
            mod_ref, a_ref, z_ref, s_ref, mask, use_high_precision_attention=True
        )
        grad_out = torch.randn_like(out_ref)
        if masked_fraction > 0.0:
            # Padding query rows are always masked out by atom_mask in OF3.
            grad_out = grad_out * mask.unsqueeze(-1)
        out_ref.backward(grad_out)

        a_tri = a0.clone().detach().requires_grad_(True)
        z_tri = z0.clone().detach().requires_grad_(True)
        s_tri = s0.clone().detach().requires_grad_(True)
        out_tri = mod_tri(
            a_tri, z_tri, s_tri, mask=mask, use_high_precision_attention=True
        )
        out_tri.backward(grad_out)

        atol = 2e-4 if dtype == torch.float32 else 3e-2
        rtol = 2e-4 if dtype == torch.float32 else 3e-2
        torch.testing.assert_close(out_tri, out_ref, rtol=rtol, atol=atol)
        torch.testing.assert_close(a_tri.grad, a_ref.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(z_tri.grad, z_ref.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(s_tri.grad, s_ref.grad, rtol=rtol, atol=atol)

        for (name, p_ref), (_, p_tri) in zip(
            mod_ref.named_parameters(), mod_tri.named_parameters()
        ):
            assert p_ref.grad is not None and p_tri.grad is not None, name
            torch.testing.assert_close(
                p_tri.grad, p_ref.grad, rtol=rtol, atol=atol, msg=name
            )


@compare_utils.skip_unless_gpu_available()
def test_atom_encoder_decoder_cache_parity_on_gpu():
    """End-to-end AtomAttentionEncoder & Decoder match PyTorch fallback on GPU."""
    import ml_collections as mlc

    torch.manual_seed(7)
    batch = random_of3_features(
        batch_size=1,
        n_token=consts.n_res,
        n_msa=consts.n_seq,
        n_templ=consts.n_templ,
    )
    batch = tensor_tree_map(lambda t: t.unsqueeze(1).cuda(), batch)
    n_atom = batch["ref_pos"].shape[-2]
    c_atom_ref = mlc.ConfigDict(
        {"element": C_ATOM_REF_ELEMENT, "name_chars": C_ATOM_REF_CHARS}
    )

    enc = (
        AtomAttentionEncoder(
            c_s=consts.c_s,
            c_z=consts.c_z,
            c_atom_ref=c_atom_ref,
            c_atom=128,
            c_atom_pair=16,
            c_token=384,
            c_hidden=32,
            add_noisy_pos=True,
            no_heads=4,
            no_blocks=3,
            n_transition=2,
            n_query=32,
            n_key=128,
            inf=1e10,
        )
        .cuda()
        .eval()
    )
    dec = (
        AtomAttentionDecoder(
            c_atom=128,
            c_atom_pair=16,
            c_token=384,
            c_hidden=32,
            no_heads=4,
            no_blocks=3,
            n_transition=2,
            n_query=32,
            n_key=128,
            inf=1e10,
        )
        .cuda()
        .eval()
    )

    rl = torch.randn((1, 5, n_atom, 3), device="cuda")
    si_trunk = torch.randn((1, 1, consts.n_res, consts.c_s), device="cuda")
    zij_trunk = torch.randn(
        (1, 1, consts.n_res, consts.n_res, consts.c_z), device="cuda"
    )
    cache = build_atom_block_cache(atom_mask=batch["atom_mask"], n_query=32, n_key=128)

    with torch.no_grad():
        ai1, ql1, cl1, plm1 = enc(
            batch=batch,
            rl=rl,
            si_trunk=si_trunk,
            zij_trunk=zij_trunk,
            use_high_precision_attention=True,
        )
        ai2, ql2, cl2, plm2 = enc(
            batch=batch,
            rl=rl,
            si_trunk=si_trunk,
            zij_trunk=zij_trunk,
            use_high_precision_attention=True,
            atom_block_cache=cache,
        )
        dec1 = dec(
            batch=batch,
            ai=ai1,
            ql=ql1,
            cl=cl1,
            plm=plm1,
            use_high_precision_attention=True,
        )
        dec2 = dec(
            batch=batch,
            ai=ai2,
            ql=ql2,
            cl=cl2,
            plm=plm2,
            use_high_precision_attention=True,
            atom_block_cache=cache,
        )

    assert torch.equal(ai1, ai2)
    assert torch.equal(ql1, ql2)
    assert torch.equal(cl1, cl2)
    assert torch.equal(plm1, plm2)
    assert torch.equal(dec1, dec2)


def test_deterministic_algorithms_forward_backward(device: str):
    """Under conftest's device fixture (deterministic CUDA), forward+backward passes."""
    with matmul_precision("highest"):
        mod = _build_module(device=device, dtype=torch.float32).train()
        a, z, s, mask = _make_cross_attn_inputs(
            batch_dims=(1, 12),
            n_atom=100,
            masked_fraction=0.2,
            dtype=torch.float32,
            device=device,
        )
        a.requires_grad_(True)
        z.requires_grad_(True)
        s.requires_grad_(True)
        out = mod(a, z, s, mask=mask, use_high_precision_attention=True)
        out.sum().backward()
        assert a.grad is not None and not torch.isnan(a.grad).any()
        assert z.grad is not None and not torch.isnan(z.grad).any()
        assert s.grad is not None and not torch.isnan(s.grad).any()


@compare_utils.skip_unless_gpu_available()
@pytest.mark.parametrize("inf_val", [1e10, float("inf")])
def test_fully_masked_query_row_no_nans_infer_and_train(inf_val: float):
    """Fully masked query rows never produce NaNs in forward or backward."""
    with matmul_precision("highest"):
        mod = _build_module(device="cuda", dtype=torch.float32, inf=inf_val).train()
        a, z, s, mask = _make_cross_attn_inputs(
            batch_dims=(1, 4),
            n_atom=64,
            masked_fraction=0.0,
            dtype=torch.float32,
            device="cuda",
        )
        mask[..., 0] = 0.0
        a.requires_grad_(True)
        z.requires_grad_(True)
        s.requires_grad_(True)

        with torch.no_grad():
            out_infer = mod(a, z, s, mask=mask, use_high_precision_attention=True)
        assert not torch.isnan(out_infer).any()
        assert not torch.isinf(out_infer).any()

        out_train = mod(a, z, s, mask=mask, use_high_precision_attention=True)
        assert not torch.isnan(out_train).any()
        assert not torch.isinf(out_train).any()

        grad_out = torch.randn_like(out_train) * mask.unsqueeze(-1)
        out_train.backward(grad_out)
        assert a.grad is not None and not torch.isnan(a.grad).any()
        assert z.grad is not None and not torch.isnan(z.grad).any()
        assert s.grad is not None and not torch.isnan(s.grad).any()


@compare_utils.skip_unless_gpu_available()
def test_5d_z_num_blocks_one_sample_varying_backward_parity():
    """5D z (S, 1, 32, 128, C_z) with num_blocks==1 must not alias z across S."""
    with matmul_precision("highest"):
        mod_ref = _build_module(device="cuda", dtype=torch.float32).train()
        mod_tri = copy.deepcopy(mod_ref).train()

        s_dim, n_atom = 4, 32
        torch.manual_seed(31)
        a0 = torch.randn((1, s_dim, n_atom, 128), device="cuda", dtype=torch.float32)
        s0 = torch.randn((1, 1, n_atom, 128), device="cuda", dtype=torch.float32)
        # 5D z with num_blocks=1 at dim 1 -> varies across S (dim 0), missing B=1
        z0 = torch.randn((s_dim, 1, 32, 128, 16), device="cuda", dtype=torch.float32)
        mask = torch.ones((1, 1, n_atom), device="cuda", dtype=torch.float32)
        mask[..., 28:] = 0.0

        a_ref = a0.clone().detach().requires_grad_(True)
        z_ref = z0.clone().detach().requires_grad_(True)
        s_ref = s0.clone().detach().requires_grad_(True)
        out_ref = _stock_cross_attn(
            mod_ref, a_ref, z_ref, s_ref, mask, use_high_precision_attention=True
        )
        grad_out = torch.randn_like(out_ref) * mask.unsqueeze(-1)
        out_ref.backward(grad_out)

        a_tri = a0.clone().detach().requires_grad_(True)
        z_tri = z0.clone().detach().requires_grad_(True)
        s_tri = s0.clone().detach().requires_grad_(True)
        out_tri = mod_tri(
            a_tri, z_tri, s_tri, mask=mask, use_high_precision_attention=True
        )
        out_tri.backward(grad_out)

        torch.testing.assert_close(out_tri, out_ref, rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(a_tri.grad, a_ref.grad, rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(z_tri.grad, z_ref.grad, rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(s_tri.grad, s_ref.grad, rtol=2e-4, atol=2e-4)


@compare_utils.skip_unless_gpu_available()
@pytest.mark.parametrize("n_atom", [32, 129])
def test_triton_boundary_n_atom_parity_and_fp16_bwd(n_atom: int):
    """Exact n_atom==n_query (32), non-multiple 129, and FP16 backward parity."""
    with matmul_precision("high"):
        mod_ref = _build_module(device="cuda", dtype=torch.float16).train()
        mod_tri = copy.deepcopy(mod_ref).train()

        a0, z0, s0, mask = _make_cross_attn_inputs(
            batch_dims=(1, 4),
            n_atom=n_atom,
            masked_fraction=0.1,
            dtype=torch.float16,
            device="cuda",
        )
        a_ref = a0.clone().detach().requires_grad_(True)
        z_ref = z0.clone().detach().requires_grad_(True)
        s_ref = s0.clone().detach().requires_grad_(True)
        out_ref = _stock_cross_attn(
            mod_ref, a_ref, z_ref, s_ref, mask, use_high_precision_attention=False
        )
        grad_out = torch.randn_like(out_ref) * mask.unsqueeze(-1)
        out_ref.backward(grad_out)

        a_tri = a0.clone().detach().requires_grad_(True)
        z_tri = z0.clone().detach().requires_grad_(True)
        s_tri = s0.clone().detach().requires_grad_(True)
        out_tri = mod_tri(
            a_tri, z_tri, s_tri, mask=mask, use_high_precision_attention=False
        )
        out_tri.backward(grad_out)

        assert not torch.isnan(out_tri).any()
        assert a_tri.grad is not None and not torch.isnan(a_tri.grad).any()
        torch.testing.assert_close(out_tri, out_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(a_tri.grad, a_ref.grad, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(z_tri.grad, z_ref.grad, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(s_tri.grad, s_ref.grad, rtol=2e-2, atol=2e-2)
