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

"""Fused SRAM-resident Triton kernel for sequence-local CrossAttentionPairBias."""

import math
import warnings
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    from openfold3.core.kernels.triton.dot_precision import (
        current_dot_precision,
        tl_dot,
    )

    _TRITON_AVAILABLE = True
except ImportError:
    warnings.warn(
        "Triton is not available; CrossAttentionPairBias will use the PyTorch path.",
        stacklevel=2,
    )
    _TRITON_AVAILABLE = False

_SUPPORTED_N_QUERY = (16, 32, 64)
_SUPPORTED_N_KEY = (16, 32, 64, 128)
_SUPPORTED_C_HIDDEN = (16, 32, 64)
_BWD_S_CHUNK = 8


def is_triton_cross_attn_eligible(
    a: torch.Tensor,
    n_atom: int,
    n_query: int | None,
    n_key: int | None,
    c_hidden: int,
    has_external_mask_bias: bool = False,
) -> bool:
    """Return True when the fused Triton CrossAttentionPairBias kernel applies."""
    if not _TRITON_AVAILABLE or not a.is_cuda:
        return False
    if n_query is None or n_key is None:
        return False
    if n_atom < n_query:
        return False
    if n_query not in _SUPPORTED_N_QUERY or n_key not in _SUPPORTED_N_KEY:
        return False
    if c_hidden not in _SUPPORTED_C_HIDDEN:
        return False
    if a.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    return not has_external_mask_bias


if _TRITON_AVAILABLE:

    @triton.jit  # type: ignore[untyped-decorator]
    def _cross_attn_fwd_infer_kernel(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_ptr,
        V_ptr,
        KP_ptr,
        VP_ptr,
        Z_ptr,
        MQ_ptr,
        MK_ptr,
        IDX_ptr,
        INV_ptr,
        O_ptr,
        stride_q_b,
        stride_q_s,
        stride_q_a,
        stride_q_h,
        stride_q_d,
        stride_k_b,
        stride_k_s,
        stride_k_a,
        stride_k_h,
        stride_k_d,
        stride_v_b,
        stride_v_s,
        stride_v_a,
        stride_v_h,
        stride_v_d,
        stride_kp_h,
        stride_kp_d,
        stride_vp_h,
        stride_vp_d,
        stride_z_b,
        stride_z_s,
        stride_z_blk,
        stride_z_m,
        stride_z_n,
        stride_z_h,
        stride_mq_b,
        stride_mq_s,
        stride_mq_blk,
        stride_mq_m,
        stride_mk_b,
        stride_mk_s,
        stride_mk_blk,
        stride_mk_n,
        stride_idx_b,
        stride_idx_s,
        stride_idx_blk,
        stride_idx_n,
        stride_inv_b,
        stride_inv_s,
        stride_inv_blk,
        stride_inv_n,
        stride_o_b,
        stride_o_s,
        stride_o_a,
        stride_o_h,
        stride_o_d,
        S_DIM,
        N_ATOM,
        softmax_scale,
        inf_val,
        N_QUERY: tl.constexpr,
        N_KEY: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_HIGH_PREC: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        blk_idx = tl.program_id(0).to(tl.int64)
        h_idx = tl.program_id(1).to(tl.int64)
        bs_idx = tl.program_id(2).to(tl.int64)
        b_idx = bs_idx // S_DIM
        s_idx = bs_idx % S_DIM

        offs_q = tl.arange(0, BLOCK_Q)
        offs_k = tl.arange(0, BLOCK_K)
        offs_d = tl.arange(0, BLOCK_D)

        q_atom_offs = tl.program_id(0) * N_QUERY + offs_q
        q_in_bounds = (offs_q < N_QUERY) & (q_atom_offs < N_ATOM)
        k_in_bounds = offs_k < N_KEY
        d_in_bounds = offs_d < DIM

        q_base = Q_ptr + (b_idx * stride_q_b + s_idx * stride_q_s + h_idx * stride_q_h)
        q = tl.load(
            q_base + (q_atom_offs[:, None] * stride_q_a + offs_d[None, :] * stride_q_d),
            mask=q_in_bounds[:, None] & d_in_bounds[None, :],
            other=0.0,
        )

        idx_base = IDX_ptr + (
            b_idx * stride_idx_b + s_idx * stride_idx_s + blk_idx * stride_idx_blk
        )
        inv_base = INV_ptr + (
            b_idx * stride_inv_b + s_idx * stride_inv_s + blk_idx * stride_inv_blk
        )
        k_idxs = tl.load(idx_base + offs_k * stride_idx_n, mask=k_in_bounds, other=0)
        k_inv = tl.load(
            inv_base + offs_k * stride_inv_n, mask=k_in_bounds, other=True
        ).to(tl.int8)

        k_base = K_ptr + (b_idx * stride_k_b + s_idx * stride_k_s + h_idx * stride_k_h)
        v_base = V_ptr + (b_idx * stride_v_b + s_idx * stride_v_s + h_idx * stride_v_h)
        k_T = tl.load(
            k_base + (k_idxs[None, :] * stride_k_a + offs_d[:, None] * stride_k_d),
            mask=k_in_bounds[None, :] & d_in_bounds[:, None] & (k_inv[None, :] == 0),
            other=0.0,
        )
        v = tl.load(
            v_base + (k_idxs[:, None] * stride_v_a + offs_d[None, :] * stride_v_d),
            mask=k_in_bounds[:, None] & d_in_bounds[None, :] & (k_inv[:, None] == 0),
            other=0.0,
        )

        kp = tl.load(
            KP_ptr + h_idx * stride_kp_h + offs_d * stride_kp_d,
            mask=d_in_bounds,
            other=0.0,
        )
        vp = tl.load(
            VP_ptr + h_idx * stride_vp_h + offs_d * stride_vp_d,
            mask=d_in_bounds,
            other=0.0,
        )
        k_T = tl.where(k_inv[None, :] == 0, k_T, kp[:, None])
        v = tl.where(k_inv[:, None] == 0, v, vp[None, :])

        if USE_HIGH_PREC:
            q = q.to(tl.float32)
            k_T = k_T.to(tl.float32)
            v = v.to(tl.float32)

        q = q * tl.full((1,), softmax_scale, dtype=q.dtype)
        qk = tl_dot(q, k_T, input_precision=DOT_PRECISION)

        z_base = Z_ptr + (
            b_idx * stride_z_b
            + s_idx * stride_z_s
            + blk_idx * stride_z_blk
            + h_idx * stride_z_h
        )
        z = tl.load(
            z_base + (offs_q[:, None] * stride_z_m + offs_k[None, :] * stride_z_n),
            mask=(offs_q < N_QUERY)[:, None] & k_in_bounds[None, :],
            other=0.0,
        ).to(tl.float32)

        mq = tl.load(
            MQ_ptr
            + (
                b_idx * stride_mq_b
                + s_idx * stride_mq_s
                + blk_idx * stride_mq_blk
                + offs_q * stride_mq_m
            ),
            mask=offs_q < N_QUERY,
            other=0.0,
        )
        mk = tl.load(
            MK_ptr
            + (
                b_idx * stride_mk_b
                + s_idx * stride_mk_s
                + blk_idx * stride_mk_blk
                + offs_k * stride_mk_n
            ),
            mask=k_in_bounds,
            other=0.0,
        )

        in_bounds = (offs_q < N_QUERY)[:, None] & k_in_bounds[None, :]
        is_valid = (mq[:, None] != 0.0) & (mk[None, :] != 0.0)
        qk = qk + z
        qk = tl.where(in_bounds, tl.where(is_valid, qk, -inf_val), float("-inf"))

        m_i = tl.max(qk, axis=1)
        m_safe = tl.where(m_i == float("-inf"), 0.0, m_i)
        p = tl.exp(qk - m_safe[:, None])
        p = tl.where(m_i[:, None] == float("-inf"), 0.0, p)
        l_i = tl.sum(p, axis=1)
        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        p_norm = p / l_safe[:, None]

        o = tl_dot(p_norm.to(v.dtype), v, input_precision=DOT_PRECISION)
        o_base = O_ptr + (b_idx * stride_o_b + s_idx * stride_o_s + h_idx * stride_o_h)
        tl.store(
            o_base + (q_atom_offs[:, None] * stride_o_a + offs_d[None, :] * stride_o_d),
            o.to(O_ptr.dtype.element_ty),
            mask=q_in_bounds[:, None] & d_in_bounds[None, :],
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _cross_attn_fwd_train_kernel(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_ptr,
        V_ptr,
        Z_ptr,
        MQ_ptr,
        MK_ptr,
        M_ptr,
        O_ptr,
        stride_q_b,
        stride_q_s,
        stride_q_blk,
        stride_q_m,
        stride_q_h,
        stride_q_d,
        stride_k_b,
        stride_k_s,
        stride_k_blk,
        stride_k_n,
        stride_k_h,
        stride_k_d,
        stride_v_b,
        stride_v_s,
        stride_v_blk,
        stride_v_n,
        stride_v_h,
        stride_v_d,
        stride_z_b,
        stride_z_s,
        stride_z_blk,
        stride_z_m,
        stride_z_n,
        stride_z_h,
        stride_mq_b,
        stride_mq_s,
        stride_mq_blk,
        stride_mq_m,
        stride_mk_b,
        stride_mk_s,
        stride_mk_blk,
        stride_mk_n,
        stride_m_b,
        stride_m_s,
        stride_m_blk,
        stride_m_h,
        stride_m_m,
        stride_o_b,
        stride_o_s,
        stride_o_blk,
        stride_o_m,
        stride_o_h,
        stride_o_d,
        S_DIM,
        softmax_scale,
        inf_val,
        N_QUERY: tl.constexpr,
        N_KEY: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_HIGH_PREC: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        blk_idx = tl.program_id(0).to(tl.int64)
        h_idx = tl.program_id(1).to(tl.int64)
        bs_idx = tl.program_id(2).to(tl.int64)
        b_idx = bs_idx // S_DIM
        s_idx = bs_idx % S_DIM

        offs_q = tl.arange(0, BLOCK_Q)
        offs_k = tl.arange(0, BLOCK_K)
        offs_d = tl.arange(0, BLOCK_D)

        q_mask = offs_q < N_QUERY
        k_mask = offs_k < N_KEY
        d_mask = offs_d < DIM

        q_base = Q_ptr + (
            b_idx * stride_q_b
            + s_idx * stride_q_s
            + blk_idx * stride_q_blk
            + h_idx * stride_q_h
        )
        k_base = K_ptr + (
            b_idx * stride_k_b
            + s_idx * stride_k_s
            + blk_idx * stride_k_blk
            + h_idx * stride_k_h
        )
        v_base = V_ptr + (
            b_idx * stride_v_b
            + s_idx * stride_v_s
            + blk_idx * stride_v_blk
            + h_idx * stride_v_h
        )

        q = tl.load(
            q_base + (offs_q[:, None] * stride_q_m + offs_d[None, :] * stride_q_d),
            mask=q_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        k_T = tl.load(
            k_base + (offs_d[:, None] * stride_k_d + offs_k[None, :] * stride_k_n),
            mask=d_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        v = tl.load(
            v_base + (offs_k[:, None] * stride_v_n + offs_d[None, :] * stride_v_d),
            mask=k_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        if USE_HIGH_PREC:
            q = q.to(tl.float32)
            k_T = k_T.to(tl.float32)
            v = v.to(tl.float32)

        q = q * tl.full((1,), softmax_scale, dtype=q.dtype)
        qk = tl_dot(q, k_T, input_precision=DOT_PRECISION)

        z_base = Z_ptr + (
            b_idx * stride_z_b
            + s_idx * stride_z_s
            + blk_idx * stride_z_blk
            + h_idx * stride_z_h
        )
        z = tl.load(
            z_base + (offs_q[:, None] * stride_z_m + offs_k[None, :] * stride_z_n),
            mask=q_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        mq = tl.load(
            MQ_ptr
            + (
                b_idx * stride_mq_b
                + s_idx * stride_mq_s
                + blk_idx * stride_mq_blk
                + offs_q * stride_mq_m
            ),
            mask=q_mask,
            other=0.0,
        )
        mk = tl.load(
            MK_ptr
            + (
                b_idx * stride_mk_b
                + s_idx * stride_mk_s
                + blk_idx * stride_mk_blk
                + offs_k * stride_mk_n
            ),
            mask=k_mask,
            other=0.0,
        )

        in_bounds = q_mask[:, None] & k_mask[None, :]
        is_valid = (mq[:, None] != 0.0) & (mk[None, :] != 0.0)
        qk = qk + z
        qk = tl.where(in_bounds, tl.where(is_valid, qk, -inf_val), float("-inf"))

        m_i = tl.max(qk, axis=1)
        m_safe = tl.where(m_i == float("-inf"), 0.0, m_i)
        p = tl.exp(qk - m_safe[:, None])
        p = tl.where(m_i[:, None] == float("-inf"), 0.0, p)
        l_i = tl.sum(p, axis=1)
        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        p_norm = p / l_safe[:, None]

        m_val = tl.where(l_i == 0.0, float("-inf"), m_i + tl.log(l_safe))
        m_base = M_ptr + (
            b_idx * stride_m_b
            + s_idx * stride_m_s
            + blk_idx * stride_m_blk
            + h_idx * stride_m_h
        )
        tl.store(m_base + offs_q * stride_m_m, m_val, mask=q_mask)

        o = tl_dot(p_norm.to(v.dtype), v, input_precision=DOT_PRECISION)
        o_base = O_ptr + (
            b_idx * stride_o_b
            + s_idx * stride_o_s
            + blk_idx * stride_o_blk
            + h_idx * stride_o_h
        )
        tl.store(
            o_base + (offs_q[:, None] * stride_o_m + offs_d[None, :] * stride_o_d),
            o.to(O_ptr.dtype.element_ty),
            mask=q_mask[:, None] & d_mask[None, :],
        )

    @triton.jit  # type: ignore[untyped-decorator]
    def _cross_attn_bwd_kernel(  # type: ignore[no-untyped-def]
        Q_ptr,
        K_ptr,
        V_ptr,
        Z_ptr,
        MQ_ptr,
        MK_ptr,
        O_ptr,
        M_ptr,
        DO_ptr,
        DQ_ptr,
        DK_ptr,
        DV_ptr,
        DZ_ptr,
        stride_q_b,
        stride_q_s,
        stride_q_blk,
        stride_q_m,
        stride_q_h,
        stride_q_d,
        stride_k_b,
        stride_k_s,
        stride_k_blk,
        stride_k_n,
        stride_k_h,
        stride_k_d,
        stride_v_b,
        stride_v_s,
        stride_v_blk,
        stride_v_n,
        stride_v_h,
        stride_v_d,
        stride_z_b,
        stride_z_s,
        stride_z_blk,
        stride_z_m,
        stride_z_n,
        stride_z_h,
        stride_mq_b,
        stride_mq_s,
        stride_mq_blk,
        stride_mq_m,
        stride_mk_b,
        stride_mk_s,
        stride_mk_blk,
        stride_mk_n,
        stride_o_b,
        stride_o_s,
        stride_o_blk,
        stride_o_m,
        stride_o_h,
        stride_o_d,
        stride_m_b,
        stride_m_s,
        stride_m_blk,
        stride_m_h,
        stride_m_m,
        stride_do_b,
        stride_do_s,
        stride_do_blk,
        stride_do_m,
        stride_do_h,
        stride_do_d,
        stride_dq_b,
        stride_dq_s,
        stride_dq_blk,
        stride_dq_m,
        stride_dq_h,
        stride_dq_d,
        stride_dk_b,
        stride_dk_s,
        stride_dk_blk,
        stride_dk_n,
        stride_dk_h,
        stride_dk_d,
        stride_dv_b,
        stride_dv_s,
        stride_dv_blk,
        stride_dv_n,
        stride_dv_h,
        stride_dv_d,
        stride_dz_b,
        stride_dz_sc,
        stride_dz_blk,
        stride_dz_m,
        stride_dz_n,
        stride_dz_h,
        S_DIM,
        S_CHUNKS,
        softmax_scale,
        inf_val,
        N_QUERY: tl.constexpr,
        N_KEY: tl.constexpr,
        DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        S_CHUNK: tl.constexpr,
        Z_SHARED_S: tl.constexpr,
        USE_HIGH_PREC: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        blk_idx = tl.program_id(0).to(tl.int64)
        h_idx = tl.program_id(1).to(tl.int64)
        bc_idx_32 = tl.program_id(2)
        bc_idx = bc_idx_32.to(tl.int64)
        b_idx = bc_idx // S_CHUNKS
        c_idx_32 = bc_idx_32 % S_CHUNKS
        c_idx = c_idx_32.to(tl.int64)

        offs_q = tl.arange(0, BLOCK_Q)
        offs_k = tl.arange(0, BLOCK_K)
        offs_d = tl.arange(0, BLOCK_D)

        q_mask = offs_q < N_QUERY
        k_mask = offs_k < N_KEY
        d_mask = offs_d < DIM
        in_bounds = q_mask[:, None] & k_mask[None, :]

        s_start = c_idx_32 * S_CHUNK
        s_end = tl.minimum(s_start + S_CHUNK, S_DIM)

        if Z_SHARED_S:
            z_base = Z_ptr + (
                b_idx * stride_z_b + blk_idx * stride_z_blk + h_idx * stride_z_h
            )
            z_shared = tl.load(
                z_base + (offs_q[:, None] * stride_z_m + offs_k[None, :] * stride_z_n),
                mask=in_bounds,
                other=0.0,
            ).to(tl.float32)
            mq_shared = tl.load(
                MQ_ptr
                + (
                    b_idx * stride_mq_b + blk_idx * stride_mq_blk + offs_q * stride_mq_m
                ),
                mask=q_mask,
                other=0.0,
            )
            mk_shared = tl.load(
                MK_ptr
                + (
                    b_idx * stride_mk_b + blk_idx * stride_mk_blk + offs_k * stride_mk_n
                ),
                mask=k_mask,
                other=0.0,
            )
            is_valid_shared = (mq_shared[:, None] != 0.0) & (mk_shared[None, :] != 0.0)
            dz_acc = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)

        for s_idx in range(s_start, s_end):
            s_idx64 = tl.zeros((), dtype=tl.int64) + s_idx
            q = tl.load(
                Q_ptr
                + (
                    b_idx * stride_q_b
                    + s_idx64 * stride_q_s
                    + blk_idx * stride_q_blk
                    + h_idx * stride_q_h
                )
                + (offs_q[:, None] * stride_q_m + offs_d[None, :] * stride_q_d),
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            k = tl.load(
                K_ptr
                + (
                    b_idx * stride_k_b
                    + s_idx64 * stride_k_s
                    + blk_idx * stride_k_blk
                    + h_idx * stride_k_h
                )
                + (offs_k[:, None] * stride_k_n + offs_d[None, :] * stride_k_d),
                mask=k_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            v = tl.load(
                V_ptr
                + (
                    b_idx * stride_v_b
                    + s_idx64 * stride_v_s
                    + blk_idx * stride_v_blk
                    + h_idx * stride_v_h
                )
                + (offs_k[:, None] * stride_v_n + offs_d[None, :] * stride_v_d),
                mask=k_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            o = tl.load(
                O_ptr
                + (
                    b_idx * stride_o_b
                    + s_idx64 * stride_o_s
                    + blk_idx * stride_o_blk
                    + h_idx * stride_o_h
                )
                + (offs_q[:, None] * stride_o_m + offs_d[None, :] * stride_o_d),
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            do = tl.load(
                DO_ptr
                + (
                    b_idx * stride_do_b
                    + s_idx64 * stride_do_s
                    + blk_idx * stride_do_blk
                    + h_idx * stride_do_h
                )
                + (offs_q[:, None] * stride_do_m + offs_d[None, :] * stride_do_d),
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            m_vec = tl.load(
                M_ptr
                + (
                    b_idx * stride_m_b
                    + s_idx64 * stride_m_s
                    + blk_idx * stride_m_blk
                    + h_idx * stride_m_h
                )
                + offs_q * stride_m_m,
                mask=q_mask,
                other=0.0,
            )

            if Z_SHARED_S:
                z = z_shared
                is_valid = is_valid_shared
            else:
                z = tl.load(
                    Z_ptr
                    + (
                        b_idx * stride_z_b
                        + s_idx64 * stride_z_s
                        + blk_idx * stride_z_blk
                        + h_idx * stride_z_h
                    )
                    + (offs_q[:, None] * stride_z_m + offs_k[None, :] * stride_z_n),
                    mask=in_bounds,
                    other=0.0,
                ).to(tl.float32)
                mq = tl.load(
                    MQ_ptr
                    + (
                        b_idx * stride_mq_b
                        + s_idx64 * stride_mq_s
                        + blk_idx * stride_mq_blk
                    )
                    + offs_q * stride_mq_m,
                    mask=q_mask,
                    other=0.0,
                )
                mk = tl.load(
                    MK_ptr
                    + (
                        b_idx * stride_mk_b
                        + s_idx64 * stride_mk_s
                        + blk_idx * stride_mk_blk
                    )
                    + offs_k * stride_mk_n,
                    mask=k_mask,
                    other=0.0,
                )
                is_valid = (mq[:, None] != 0.0) & (mk[None, :] != 0.0)

            if USE_HIGH_PREC:
                q = q.to(tl.float32)
                k = k.to(tl.float32)
                v = v.to(tl.float32)
                do = do.to(tl.float32)

            q_scaled = q * tl.full((1,), softmax_scale, dtype=q.dtype)
            qk = tl_dot(q_scaled, tl.trans(k), input_precision=DOT_PRECISION) + z
            qk = tl.where(in_bounds, tl.where(is_valid, qk, -inf_val), float("-inf"))
            m_safe = tl.where(m_vec == float("-inf"), 0.0, m_vec)
            p = tl.where(
                m_vec[:, None] == float("-inf"), 0.0, tl.exp(qk - m_safe[:, None])
            )

            dv = tl_dot(tl.trans(p).to(do.dtype), do, input_precision=DOT_PRECISION)
            d_vec = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)
            dp = tl_dot(do, tl.trans(v), input_precision=DOT_PRECISION)
            ds = p * (dp - d_vec[:, None])
            ds = tl.where(in_bounds & is_valid, ds, 0.0)

            dq = (
                tl_dot(ds.to(k.dtype), k, input_precision=DOT_PRECISION) * softmax_scale
            )
            dk = (
                tl_dot(tl.trans(ds).to(q.dtype), q, input_precision=DOT_PRECISION)
                * softmax_scale
            )

            tl.store(
                DQ_ptr
                + (
                    b_idx * stride_dq_b
                    + s_idx64 * stride_dq_s
                    + blk_idx * stride_dq_blk
                    + h_idx * stride_dq_h
                )
                + (offs_q[:, None] * stride_dq_m + offs_d[None, :] * stride_dq_d),
                dq.to(DQ_ptr.dtype.element_ty),
                mask=q_mask[:, None] & d_mask[None, :],
            )
            tl.store(
                DK_ptr
                + (
                    b_idx * stride_dk_b
                    + s_idx64 * stride_dk_s
                    + blk_idx * stride_dk_blk
                    + h_idx * stride_dk_h
                )
                + (offs_k[:, None] * stride_dk_n + offs_d[None, :] * stride_dk_d),
                dk.to(DK_ptr.dtype.element_ty),
                mask=k_mask[:, None] & d_mask[None, :],
            )
            tl.store(
                DV_ptr
                + (
                    b_idx * stride_dv_b
                    + s_idx64 * stride_dv_s
                    + blk_idx * stride_dv_blk
                    + h_idx * stride_dv_h
                )
                + (offs_k[:, None] * stride_dv_n + offs_d[None, :] * stride_dv_d),
                dv.to(DV_ptr.dtype.element_ty),
                mask=k_mask[:, None] & d_mask[None, :],
            )

            if Z_SHARED_S:
                dz_acc += ds
            else:
                tl.store(
                    DZ_ptr
                    + (
                        b_idx * stride_dz_b
                        + s_idx64 * stride_dz_sc
                        + blk_idx * stride_dz_blk
                        + h_idx * stride_dz_h
                    )
                    + (offs_q[:, None] * stride_dz_m + offs_k[None, :] * stride_dz_n),
                    ds.to(DZ_ptr.dtype.element_ty),
                    mask=in_bounds,
                )

        if Z_SHARED_S:
            tl.store(
                DZ_ptr
                + (
                    b_idx * stride_dz_b
                    + c_idx * stride_dz_sc
                    + blk_idx * stride_dz_blk
                    + h_idx * stride_dz_h
                )
                + (offs_q[:, None] * stride_dz_m + offs_k[None, :] * stride_dz_n),
                dz_acc.to(DZ_ptr.dtype.element_ty),
                mask=in_bounds,
            )

    def _canonicalize_bs(
        t: torch.Tensor,
        batch_dims: tuple[int, ...],
        tail_ndim: int,
    ) -> tuple[torch.Tensor, int, int]:
        """Reshape leading batch dims to (B, S, *tail) with zero-copy expand."""
        expected_ndim = len(batch_dims) + tail_ndim
        if t.ndim < expected_ndim:
            t = t.reshape((1,) * (expected_ndim - t.ndim) + tuple(t.shape))
        if len(batch_dims) == 0:
            return t.unsqueeze(0).unsqueeze(0), 1, 1
        if len(batch_dims) == 1:
            b_size = batch_dims[0]
            if t.shape[:1] != batch_dims:
                t = t.expand(b_size, *t.shape[1:])
            return t.unsqueeze(1), b_size, 1
        if len(batch_dims) == 2:
            b_size, s_size = batch_dims
            if t.shape[:2] != batch_dims:
                t = t.expand(b_size, s_size, *t.shape[2:])
            return t, b_size, s_size

        lead_dims = batch_dims[:-1]
        s_size = batch_dims[-1]
        b_size = int(math.prod(lead_dims))
        if t.shape[:-tail_ndim] != batch_dims:
            # Broadcast only lead dims that differ, preserving s_size broadcast if 1.
            t_s = t.shape[len(lead_dims)] if len(t.shape) > tail_ndim else 1
            t = t.expand(*lead_dims, t_s, *t.shape[-tail_ndim:])
            if t_s != s_size:
                t = t.expand(*lead_dims, s_size, *t.shape[-tail_ndim:])
        return t.reshape(b_size, s_size, *t.shape[-tail_ndim:]), b_size, s_size

    class _TritonCrossAttentionPairBiasFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            z_bias: torch.Tensor,
            atom_mask_q: torch.Tensor,
            atom_mask_k: torch.Tensor,
            batch_dims: tuple[int, ...],
            inf: float,
            use_high_precision: bool,
        ) -> torch.Tensor:
            q_5d, b_size, s_size = _canonicalize_bs(q, batch_dims, 4)
            k_5d, _, _ = _canonicalize_bs(k, batch_dims, 4)
            v_5d, _, _ = _canonicalize_bs(v, batch_dims, 4)
            z_5d, _, _ = _canonicalize_bs(z_bias, batch_dims, 4)
            mq_5d, _, _ = _canonicalize_bs(atom_mask_q, batch_dims, 2)
            mk_5d, _, _ = _canonicalize_bs(atom_mask_k, batch_dims, 2)

            if not q_5d.is_contiguous():
                q_5d = q_5d.contiguous()
            if not k_5d.is_contiguous():
                k_5d = k_5d.contiguous()
            if not v_5d.is_contiguous():
                v_5d = v_5d.contiguous()

            _, _, num_blocks, n_query, n_heads, c_hidden = q_5d.shape
            n_key = k_5d.shape[3]

            block_q = triton.next_power_of_2(n_query)
            block_k = triton.next_power_of_2(n_key)
            block_d = max(triton.next_power_of_2(c_hidden), 16)

            use_high_prec = use_high_precision and q_5d.dtype != torch.float32
            dot_precision = current_dot_precision(
                fp32_operands=(q_5d.dtype == torch.float32) or use_high_prec
            )
            softmax_scale = c_hidden**-0.5

            o_5d = torch.empty_like(q_5d)
            m_5d = torch.empty(
                (b_size, s_size, num_blocks, n_heads, n_query),
                device=q_5d.device,
                dtype=torch.float32,
            )

            grid = (num_blocks, n_heads, b_size * s_size)
            _cross_attn_fwd_train_kernel[grid](
                q_5d,
                k_5d,
                v_5d,
                z_5d,
                mq_5d,
                mk_5d,
                m_5d,
                o_5d,
                q_5d.stride(0),
                q_5d.stride(1),
                q_5d.stride(2),
                q_5d.stride(3),
                q_5d.stride(4),
                q_5d.stride(5),
                k_5d.stride(0),
                k_5d.stride(1),
                k_5d.stride(2),
                k_5d.stride(3),
                k_5d.stride(4),
                k_5d.stride(5),
                v_5d.stride(0),
                v_5d.stride(1),
                v_5d.stride(2),
                v_5d.stride(3),
                v_5d.stride(4),
                v_5d.stride(5),
                z_5d.stride(0),
                z_5d.stride(1),
                z_5d.stride(2),
                z_5d.stride(3),
                z_5d.stride(4),
                z_5d.stride(5),
                mq_5d.stride(0),
                mq_5d.stride(1),
                mq_5d.stride(2),
                mq_5d.stride(3),
                mk_5d.stride(0),
                mk_5d.stride(1),
                mk_5d.stride(2),
                mk_5d.stride(3),
                m_5d.stride(0),
                m_5d.stride(1),
                m_5d.stride(2),
                m_5d.stride(3),
                m_5d.stride(4),
                o_5d.stride(0),
                o_5d.stride(1),
                o_5d.stride(2),
                o_5d.stride(3),
                o_5d.stride(4),
                o_5d.stride(5),
                S_DIM=s_size,
                softmax_scale=softmax_scale,
                inf_val=float(inf),
                N_QUERY=n_query,
                N_KEY=n_key,
                DIM=c_hidden,
                BLOCK_Q=block_q,
                BLOCK_K=block_k,
                BLOCK_D=block_d,
                USE_HIGH_PREC=use_high_prec,
                DOT_PRECISION=dot_precision,
                num_warps=(
                    8
                    if dot_precision == "ieee"
                    and (q_5d.dtype == torch.float32 or use_high_prec)
                    else 4
                ),
                num_stages=2,
            )

            ctx.save_for_backward(q_5d, k_5d, v_5d, z_5d, mq_5d, mk_5d, o_5d, m_5d)
            ctx.batch_dims = batch_dims
            ctx.z_orig_shape = z_bias.shape
            ctx.b_size = b_size
            ctx.s_size = s_size
            ctx.softmax_scale = softmax_scale
            ctx.inf_val = float(inf)
            ctx.use_high_prec = use_high_prec
            ctx.dot_precision = dot_precision
            ctx.z_shared_s = (
                s_size > 1
                and z_5d.stride(1) == 0
                and mq_5d.stride(1) == 0
                and mk_5d.stride(1) == 0
            )

            return o_5d.reshape((*batch_dims, num_blocks, n_query, n_heads, c_hidden))

        @staticmethod
        def backward(
            ctx: Any,
            grad_o: torch.Tensor,
        ) -> tuple[torch.Tensor | None, ...]:
            q_5d, k_5d, v_5d, z_5d, mq_5d, mk_5d, o_5d, m_5d = ctx.saved_tensors
            batch_dims: tuple[int, ...] = ctx.batch_dims
            b_size: int = ctx.b_size
            s_size: int = ctx.s_size
            _, _, num_blocks, n_query, n_heads, c_hidden = q_5d.shape
            n_key = k_5d.shape[3]

            do_5d = grad_o.reshape(
                (b_size, s_size, num_blocks, n_query, n_heads, c_hidden)
            )
            if not do_5d.is_contiguous():
                do_5d = do_5d.contiguous()

            dq_5d = torch.empty_like(q_5d)
            dk_5d = torch.empty_like(k_5d)
            dv_5d = torch.empty_like(v_5d)

            z_shared_s: bool = ctx.z_shared_s
            if z_shared_s:
                s_chunk = min(_BWD_S_CHUNK, s_size)
                s_chunks = triton.cdiv(s_size, s_chunk)
                dz_dtype = torch.float32 if s_chunks > 1 else z_5d.dtype
                dz_buf = torch.empty(
                    (b_size, s_chunks, num_blocks, n_query, n_key, n_heads),
                    device=z_5d.device,
                    dtype=dz_dtype,
                )
            else:
                s_chunk = 1
                s_chunks = s_size
                dz_buf = torch.empty(
                    (b_size, s_size, num_blocks, n_query, n_key, n_heads),
                    device=z_5d.device,
                    dtype=z_5d.dtype,
                )

            block_q = triton.next_power_of_2(n_query)
            block_k = triton.next_power_of_2(n_key)
            block_d = max(triton.next_power_of_2(c_hidden), 16)

            grid = (num_blocks, n_heads, b_size * s_chunks)
            _cross_attn_bwd_kernel[grid](
                q_5d,
                k_5d,
                v_5d,
                z_5d,
                mq_5d,
                mk_5d,
                o_5d,
                m_5d,
                do_5d,
                dq_5d,
                dk_5d,
                dv_5d,
                dz_buf,
                q_5d.stride(0),
                q_5d.stride(1),
                q_5d.stride(2),
                q_5d.stride(3),
                q_5d.stride(4),
                q_5d.stride(5),
                k_5d.stride(0),
                k_5d.stride(1),
                k_5d.stride(2),
                k_5d.stride(3),
                k_5d.stride(4),
                k_5d.stride(5),
                v_5d.stride(0),
                v_5d.stride(1),
                v_5d.stride(2),
                v_5d.stride(3),
                v_5d.stride(4),
                v_5d.stride(5),
                z_5d.stride(0),
                z_5d.stride(1),
                z_5d.stride(2),
                z_5d.stride(3),
                z_5d.stride(4),
                z_5d.stride(5),
                mq_5d.stride(0),
                mq_5d.stride(1),
                mq_5d.stride(2),
                mq_5d.stride(3),
                mk_5d.stride(0),
                mk_5d.stride(1),
                mk_5d.stride(2),
                mk_5d.stride(3),
                o_5d.stride(0),
                o_5d.stride(1),
                o_5d.stride(2),
                o_5d.stride(3),
                o_5d.stride(4),
                o_5d.stride(5),
                m_5d.stride(0),
                m_5d.stride(1),
                m_5d.stride(2),
                m_5d.stride(3),
                m_5d.stride(4),
                do_5d.stride(0),
                do_5d.stride(1),
                do_5d.stride(2),
                do_5d.stride(3),
                do_5d.stride(4),
                do_5d.stride(5),
                dq_5d.stride(0),
                dq_5d.stride(1),
                dq_5d.stride(2),
                dq_5d.stride(3),
                dq_5d.stride(4),
                dq_5d.stride(5),
                dk_5d.stride(0),
                dk_5d.stride(1),
                dk_5d.stride(2),
                dk_5d.stride(3),
                dk_5d.stride(4),
                dk_5d.stride(5),
                dv_5d.stride(0),
                dv_5d.stride(1),
                dv_5d.stride(2),
                dv_5d.stride(3),
                dv_5d.stride(4),
                dv_5d.stride(5),
                dz_buf.stride(0),
                dz_buf.stride(1),
                dz_buf.stride(2),
                dz_buf.stride(3),
                dz_buf.stride(4),
                dz_buf.stride(5),
                S_DIM=s_size,
                S_CHUNKS=s_chunks,
                softmax_scale=ctx.softmax_scale,
                inf_val=ctx.inf_val,
                N_QUERY=n_query,
                N_KEY=n_key,
                DIM=c_hidden,
                BLOCK_Q=block_q,
                BLOCK_K=block_k,
                BLOCK_D=block_d,
                S_CHUNK=s_chunk,
                Z_SHARED_S=z_shared_s,
                USE_HIGH_PREC=ctx.use_high_prec,
                DOT_PRECISION=ctx.dot_precision,
                num_warps=(
                    8
                    if ctx.dot_precision == "ieee"
                    and (q_5d.dtype == torch.float32 or ctx.use_high_prec)
                    else 4
                ),
                num_stages=2,
            )

            z_orig_shape: tuple[int, ...] = ctx.z_orig_shape
            if z_shared_s:
                d_z = (
                    dz_buf.sum(dim=1, keepdim=True).to(z_5d.dtype)
                    if s_chunks > 1
                    else dz_buf
                )
                lead_dims = batch_dims[:-1]
                z_full_ndim = len(batch_dims) + 4
                z_prefix = (1,) * (z_full_ndim - len(z_orig_shape)) + tuple(
                    z_orig_shape[: max(len(z_orig_shape) - 4, 0)]
                )
                d_z = d_z.reshape((*lead_dims, 1, num_blocks, n_query, n_key, n_heads))
                reduce_dims = [
                    i
                    for i, d_sz in enumerate(lead_dims)
                    if z_prefix[i] == 1 and d_sz > 1
                ]
                if reduce_dims:
                    d_z = d_z.sum(dim=reduce_dims, keepdim=True)
                d_z = d_z.reshape(z_orig_shape)
            else:
                d_z = dz_buf.reshape((*batch_dims, num_blocks, n_query, n_key, n_heads))
                z_prefix = (1,) * (len(batch_dims) + 4 - len(z_orig_shape)) + tuple(
                    z_orig_shape[: max(len(z_orig_shape) - 4, 0)]
                )
                reduce_dims = [
                    i
                    for i, d_sz in enumerate(z_prefix)
                    if d_sz == 1 and batch_dims[i] > 1
                ]
                if reduce_dims:
                    d_z = d_z.sum(dim=reduce_dims, keepdim=True)
                d_z = d_z.reshape(z_orig_shape)

            dq = dq_5d.reshape((*batch_dims, num_blocks, n_query, n_heads, c_hidden))
            dk = dk_5d.reshape((*batch_dims, num_blocks, n_key, n_heads, c_hidden))
            dv = dv_5d.reshape((*batch_dims, num_blocks, n_key, n_heads, c_hidden))
            return dq, dk, dv, d_z, None, None, None, None, None


def triton_cross_attention_infer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_pad: torch.Tensor,
    v_pad: torch.Tensor,
    z_bias: torch.Tensor,
    atom_mask_q: torch.Tensor,
    atom_mask_k: torch.Tensor,
    key_block_idxs: torch.Tensor,
    invalid_mask: torch.Tensor,
    batch_dims: tuple[int, ...],
    n_query: int,
    n_key: int,
    inf: float,
    use_high_precision: bool,
) -> torch.Tensor:
    """Fused no-grad CrossAttentionPairBias operating directly on unblocked Q/K/V."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")

    q_4d, b_size, s_size = _canonicalize_bs(q, batch_dims, 3)
    k_4d, _, _ = _canonicalize_bs(k, batch_dims, 3)
    v_4d, _, _ = _canonicalize_bs(v, batch_dims, 3)
    z_5d, _, _ = _canonicalize_bs(z_bias, batch_dims, 4)
    mq_3d, _, _ = _canonicalize_bs(atom_mask_q, batch_dims, 2)
    mk_3d, _, _ = _canonicalize_bs(atom_mask_k, batch_dims, 2)
    idx_3d, _, _ = _canonicalize_bs(key_block_idxs, batch_dims, 2)
    inv_3d, _, _ = _canonicalize_bs(invalid_mask, batch_dims, 2)

    if not q_4d.is_contiguous():
        q_4d = q_4d.contiguous()
    if not k_4d.is_contiguous():
        k_4d = k_4d.contiguous()
    if not v_4d.is_contiguous():
        v_4d = v_4d.contiguous()

    _, _, n_atom, n_heads, c_hidden = q_4d.shape
    num_blocks = z_5d.shape[2]

    block_q = triton.next_power_of_2(n_query)
    block_k = triton.next_power_of_2(n_key)
    block_d = max(triton.next_power_of_2(c_hidden), 16)

    use_high_prec = use_high_precision and q_4d.dtype != torch.float32
    dot_precision = current_dot_precision(
        fp32_operands=(q_4d.dtype == torch.float32) or use_high_prec
    )
    softmax_scale = c_hidden**-0.5

    o_4d = torch.empty_like(q_4d)
    grid = (num_blocks, n_heads, b_size * s_size)
    _cross_attn_fwd_infer_kernel[grid](
        q_4d,
        k_4d,
        v_4d,
        k_pad,
        v_pad,
        z_5d,
        mq_3d,
        mk_3d,
        idx_3d,
        inv_3d,
        o_4d,
        q_4d.stride(0),
        q_4d.stride(1),
        q_4d.stride(2),
        q_4d.stride(3),
        q_4d.stride(4),
        k_4d.stride(0),
        k_4d.stride(1),
        k_4d.stride(2),
        k_4d.stride(3),
        k_4d.stride(4),
        v_4d.stride(0),
        v_4d.stride(1),
        v_4d.stride(2),
        v_4d.stride(3),
        v_4d.stride(4),
        k_pad.stride(0),
        k_pad.stride(1),
        v_pad.stride(0),
        v_pad.stride(1),
        z_5d.stride(0),
        z_5d.stride(1),
        z_5d.stride(2),
        z_5d.stride(3),
        z_5d.stride(4),
        z_5d.stride(5),
        mq_3d.stride(0),
        mq_3d.stride(1),
        mq_3d.stride(2),
        mq_3d.stride(3),
        mk_3d.stride(0),
        mk_3d.stride(1),
        mk_3d.stride(2),
        mk_3d.stride(3),
        idx_3d.stride(0),
        idx_3d.stride(1),
        idx_3d.stride(2),
        idx_3d.stride(3),
        inv_3d.stride(0),
        inv_3d.stride(1),
        inv_3d.stride(2),
        inv_3d.stride(3),
        o_4d.stride(0),
        o_4d.stride(1),
        o_4d.stride(2),
        o_4d.stride(3),
        o_4d.stride(4),
        S_DIM=s_size,
        N_ATOM=n_atom,
        softmax_scale=softmax_scale,
        inf_val=float(inf),
        N_QUERY=n_query,
        N_KEY=n_key,
        DIM=c_hidden,
        BLOCK_Q=block_q,
        BLOCK_K=block_k,
        BLOCK_D=block_d,
        USE_HIGH_PREC=use_high_prec,
        DOT_PRECISION=dot_precision,
        num_warps=(
            8
            if dot_precision == "ieee"
            and (q_4d.dtype == torch.float32 or use_high_prec)
            else 4
        ),
        num_stages=2,
    )

    return o_4d.reshape((*batch_dims, n_atom, n_heads, c_hidden))


def triton_cross_attention_train(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z_bias: torch.Tensor,
    atom_mask_q: torch.Tensor,
    atom_mask_k: torch.Tensor,
    batch_dims: tuple[int, ...],
    inf: float,
    use_high_precision: bool,
) -> torch.Tensor:
    """Autograd-enabled fused Triton CrossAttentionPairBias for blocked Q/K/V."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    out: torch.Tensor = _TritonCrossAttentionPairBiasFn.apply(  # type: ignore[no-untyped-call]
        q,
        k,
        v,
        z_bias,
        atom_mask_q,
        atom_mask_k,
        batch_dims,
        inf,
        use_high_precision,
    )
    return out
