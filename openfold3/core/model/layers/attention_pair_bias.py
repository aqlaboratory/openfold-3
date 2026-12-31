# Copyright 2026 AlQuraishi Laboratory
# Copyright 2026 Advanced Micro Devices, Inc.
# Copyright 2021 DeepMind Technologies Limited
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

"""Attention layer with pair bias."""

from typing import cast

import torch
from ml_collections import ConfigDict
from torch import nn

import openfold3.core.config.default_linear_init_config as lin_init
from openfold3.core.kernels.triton.cross_attention import (
    is_triton_cross_attn_eligible,
    triton_cross_attention_infer,
    triton_cross_attention_train,
)
from openfold3.core.model.primitives import (
    AdaLN,
    Attention,
    LayerNorm,
    Linear,
)
from openfold3.core.utils.atom_attention_block_utils import (
    AtomBlockCache,
    build_atom_block_cache,
    convert_single_rep_to_blocks,
    gather_key_blocks,
)
from openfold3.core.utils.tensor_utils import permute_final_dims


class AttentionPairBias(nn.Module):
    """Attention layer with pair bias.

    Implements AF3 Algorithm 24 for the trunk.
    """

    def __init__(
        self,
        c_q: int,
        c_k: int,
        c_v: int,
        c_s: int,
        c_z: int,
        c_hidden: int,
        no_heads: int,
        gating: bool = True,
        inf=1e9,
        linear_init_params: ConfigDict | None = lin_init.att_pair_bias_init,
    ):
        """
        Args:
            c_q:
                Input dimension of query data
            c_k:
                Input dimension of key data
            c_v:
                Input dimension of value data
            c_s:
                Single activation channel dimension
            c_z:
                Pair activation channel dimension
            c_hidden:
                Per-head hidden dimension
            no_heads:
                Number of attention heads
            gating:
                Whether the output should be gated using query data
            inf:
                Large constant used to create mask for attention logits
            linear_init_params:
                Linear layer initialization parameters
        """
        super().__init__()

        self.c_q = c_q
        self.c_s = c_s
        self.c_z = c_z
        self.inf = inf

        self.layer_norm_a = LayerNorm(c_in=self.c_q)

        self.layer_norm_z = LayerNorm(self.c_z, **linear_init_params.layer_norm_z)
        self.linear_z = Linear(self.c_z, no_heads, **linear_init_params.linear_z)

        self.mha = Attention(
            c_q=c_q,
            c_k=c_k,
            c_v=c_v,
            c_hidden=c_hidden,
            no_heads=no_heads,
            gating=gating,
            linear_init_params=linear_init_params.mha,
        )

        self.sigmoid = nn.Sigmoid()

    def _prep_bias(
        self,
        a: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        """
        Args:
            a:
                [*, N, C_q] Token or atom-level embedding
            z:
                [*, N, N, C_z] Pair embedding
            mask:
                [*, N] Mask for token or atom-level embedding

        Returns:
            List of bias terms. Includes the pair bias and attention mask.
        """
        if mask is None:
            # [*, N]
            mask = a.new_ones(
                a.shape[:-1],
            )

        # DS kernel has strict shape asserts and expects the mask to be
        # tiled to the correct shape for the batch dims
        batch_dims = a.shape[:-2]
        mask = mask.expand((*batch_dims, -1))

        # [*, 1, 1, N]
        mask_bias = (self.inf * (mask - 1))[..., None, None, :]
        biases = [mask_bias]

        # [*, N, N, C_z]
        z = self.layer_norm_z(z)

        # [*, N, N, no_heads]
        z = self.linear_z(z)

        # [*, no_heads, N, N]
        z = permute_final_dims(z, [2, 0, 1])

        biases.append(z)

        return biases

    def forward(
        self,
        a: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
        use_deepspeed_evo_attention: bool = False,
        use_cueq_triangle_kernels: bool = False,
        use_triton_triangle_kernels: bool = False,
        use_lma: bool = False,
        use_high_precision_attention: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            a:
                [*, N, C_q] Token or atom-level embedding
            z:
                [*, N, N, C_z] Pair embedding
            mask:
                [*, N] Mask for token or atom-level embedding
            use_deepspeed_evo_attention:
                Whether to use DeepSpeed Evo Attention kernel
            use_cueq_triangle_kernels:
                Whether to use CuEquivariance kernels
            use_triton_triangle_kernels:
                Whether to use Triton triangle attention kernel
            use_lma:
                Whether to use LMA
            use_high_precision_attention:
                Whether to run attention in high precision
        Returns:
            [*, N, C_q] attention updated token or atom-level embedding
        """
        a = self.layer_norm_a(a)

        biases = self._prep_bias(a=a, z=z, mask=mask)

        # TODO: Make this less awkward, DS kernel has strict shape asserts
        #  and expects batch and seq dims to exist
        #  Current reshape function only expects missing batch dim
        batch_dims = a.shape[:-2]
        reshape_for_ds_kernel = (
            use_deepspeed_evo_attention
            or use_cueq_triangle_kernels
            or use_triton_triangle_kernels
        ) and len(batch_dims) == 1
        if reshape_for_ds_kernel:
            a = a.unsqueeze(1)
            biases = [b.unsqueeze(1) for b in biases]

        a = self.mha(
            q_x=a,
            kv_x=a,
            biases=biases,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            use_triton_triangle_kernels=use_triton_triangle_kernels,
            use_lma=use_lma,
            use_high_precision=use_high_precision_attention,
        )

        if reshape_for_ds_kernel:
            a = a.squeeze(1)

        return a


def mask_bias_from_mask(mask: torch.Tensor, inf: float) -> torch.Tensor:
    """Turn a [*, N] mask into the [*, 1, 1, N] additive attention bias.

    Kept separate from ``build_mask_bias`` so a caller that already has the
    mask in the right shape -- the pair-bias cache, which folds it in once per
    rollout -- does not have to fake an ``a`` operand.
    """
    return (inf * (mask - 1))[..., None, None, :]


def build_mask_bias(
    a: torch.Tensor,
    mask: torch.Tensor | None,
    inf: float,
    tile_batch: bool = False,
) -> torch.Tensor | None:
    """Build the additive mask bias shared by every layer of a block stack.

    Args:
        a:
            [*, N, C] Token or atom-level embedding
        mask:
            [*, N] Mask for token or atom-level embedding. When None there is
            nothing to mask and no bias is needed.
        inf:
            Large constant used to create mask for attention logits
        tile_batch:
            Materialize the mask over the batch dims of ``a``. The DeepSpeed,
            cuEq, and Triton kernels assert on concrete batch dims, so they need
            the tiled form. The eager and SDPA paths broadcast a leading
            singleton instead, which keeps one copy when the rollout sample dim
            is shared and preserves the stride-zero mask fast path.

    Returns:
        [*, 1, 1, N] Mask bias, or None if ``mask`` is None.
    """
    if mask is None:
        return None

    if tile_batch:
        mask = mask.expand((*a.shape[:-2], -1))
    else:
        # Pad on the left with singletons so the mask keeps its own batch dims
        # but broadcasts across any batch dims it does not have (the rollout
        # sample dim, and the atom stack's block axis).
        n_lead = max(len(a.shape) - 1 - mask.dim(), 0)
        mask = mask.reshape((1,) * n_lead + tuple(mask.shape))

    return mask_bias_from_mask(mask=mask, inf=inf)


class DiffusionAttentionPairBias(nn.Module):
    """Attention layer with pair bias.

    Implements AF3 Algorithm 24 for the trunk with adaptive layernorm.
    """

    def __init__(
        self,
        c_q: int,
        c_k: int,
        c_v: int,
        c_s: int,
        c_z: int,
        c_hidden: int,
        no_heads: int,
        gating: bool = True,
        inf=1e9,
        linear_init_params: ConfigDict | None = lin_init.diffusion_att_pair_bias_init,
    ):
        """
        Args:
            c_q:
                Input dimension of query data
            c_k:
                Input dimension of key data
            c_v:
                Input dimension of value data
            c_s:
                Single activation channel dimension
            c_z:
                Pair activation channel dimension
            c_hidden:
                Per-head hidden dimension
            no_heads:
                Number of attention heads
            gating:
                Whether the output should be gated using query data
            inf:
                Large constant used to create mask for attention logits
            linear_init_params:
                Linear layer initialization parameters
        """
        super().__init__()

        self.c_q = c_q
        self.c_s = c_s
        self.c_z = c_z
        self.inf = inf

        self.layer_norm_a = AdaLN(
            c_a=self.c_q, c_s=self.c_s, linear_init_params=linear_init_params.ada_ln
        )

        self.linear_ada_out = Linear(
            self.c_s, self.c_q, **linear_init_params.linear_ada_out
        )

        self.linear_z = Linear(self.c_z, no_heads, **linear_init_params.linear_z)

        self.mha = Attention(
            c_q=c_q,
            c_k=c_k,
            c_v=c_v,
            c_hidden=c_hidden,
            no_heads=no_heads,
            gating=gating,
            linear_init_params=linear_init_params.mha,
        )

        self.sigmoid = nn.Sigmoid()

    def project_pair_bias(self, z: torch.Tensor) -> torch.Tensor:
        """Project a pair embedding to a per-head attention bias.

        Args:
            z:
                [*, N, N, C_z] Pair embedding

        Returns:
            [*, no_heads, N, N] Pair bias. This is the ``permute_final_dims``
            view and is left strided; ``project_cached_pair_bias`` is the
            variant for a bias that will be read more than once.
        """
        return cast(torch.Tensor, permute_final_dims(self.linear_z(z), [2, 0, 1]))

    def project_cached_pair_bias(self, z: torch.Tensor) -> torch.Tensor:
        """Project a pair bias that will be reused across denoising steps.

        Args:
            z:
                [*, N, N, C_z] Pair embedding

        Returns:
            [*, no_heads, N, N] Pair bias, materialized contiguously.
        """
        # ``permute_final_dims`` yields a view whose last dim has stride
        # ``no_heads``, so reading it in attention costs roughly 3x the
        # bandwidth of a contiguous tensor (184-189 GB/s vs 607 GB/s measured
        # on an RTX 4090). That copy is only worth paying when the bias is read
        # many times: amortized against ~200 rollout steps it is worth 18.3
        # ms/step, but paid every step on the uncached path it is a 5%
        # regression, because there the projection is already bandwidth-bound
        # on ``z`` and the copy is pure overhead on top of it.
        return self.project_pair_bias(z).contiguous()

    def _prep_bias(
        self,
        z: torch.Tensor,
        mask_bias: torch.Tensor | None,
        pair_bias: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """
        Args:
            z:
                [*, N, N, C_z] Pair embedding
            mask_bias:
                [*, 1, 1, N] Mask bias, or None when there is nothing to mask
            pair_bias:
                [*, no_heads, N, N] Precomputed pair bias, or None to project
                ``z`` here

        Returns:
            List of bias terms. Includes the pair bias and, when present, the
            attention mask.
        """
        if pair_bias is None:
            pair_bias = self.project_pair_bias(z)

        if mask_bias is None:
            return [pair_bias]

        return [mask_bias, pair_bias]

    def forward(
        self,
        a: torch.Tensor,
        z: torch.Tensor,
        s: torch.Tensor,
        mask: torch.Tensor | None = None,
        use_deepspeed_evo_attention: bool = False,
        use_cueq_triangle_kernels: bool = False,
        use_triton_triangle_kernels: bool = False,
        use_lma: bool = False,
        use_high_precision_attention: bool = False,
        mask_bias: torch.Tensor | None = None,
        pair_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            a:
                [*, N, C_q] Token or atom-level embedding
            z:
                [*, N, N, C_z] Pair embedding
            s:
                [*, N, C_s] Single embedding. Used in AdaLN.
            mask:
                [*, N] Mask for token or atom-level embedding. Ignored when
                ``mask_bias`` or ``pair_bias`` is given. The cached pair bias
                already carries the token mask.
            use_deepspeed_evo_attention:
                Whether to use DeepSpeed Evo Attention kernel
            use_cueq_triangle_kernels:
                Whether to use CuEquivariance kernels
            use_triton_triangle_kernels:
                Whether to use Triton triangle attention kernel
            use_lma:
                Whether to use LMA
            use_high_precision_attention:
                Whether to run attention in high precision
            mask_bias:
                [*, 1, 1, N] Mask bias shared across the block stack. Built
                from ``mask`` when omitted.
            pair_bias:
                [*, no_heads, N, N] Pair bias precomputed once per rollout.
                Projected from ``z`` when omitted.
        Returns
            [*, N, C_q] attention updated token or atom-level embedding
        """
        a = self.layer_norm_a(a, s)

        if mask_bias is None and pair_bias is None:
            mask_bias = build_mask_bias(
                a=a,
                mask=mask,
                inf=self.inf,
                tile_batch=(
                    use_deepspeed_evo_attention
                    or use_cueq_triangle_kernels
                    or use_triton_triangle_kernels
                ),
            )

        biases = self._prep_bias(z=z, mask_bias=mask_bias, pair_bias=pair_bias)

        # TODO: Make this less awkward, DS kernel has strict shape asserts
        #  and expects batch and seq dims to exist
        #  Current reshape function only expects missing batch dim
        batch_dims = a.shape[:-2]
        reshape_for_ds_kernel = (
            use_deepspeed_evo_attention
            or use_cueq_triangle_kernels
            or use_triton_triangle_kernels
        ) and len(batch_dims) == 1
        if reshape_for_ds_kernel:
            a = a.unsqueeze(1)
            biases = [b.unsqueeze(1) for b in biases]

        a = self.mha(
            q_x=a,
            kv_x=a,
            biases=biases,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            use_triton_triangle_kernels=use_triton_triangle_kernels,
            use_lma=use_lma,
            use_high_precision=use_high_precision_attention,
        )

        if reshape_for_ds_kernel:
            a = a.squeeze(1)

        a = self.sigmoid(self.linear_ada_out(s)) * a

        return a


class CrossAttentionPairBias(nn.Module):
    """Attention layer with pair bias and neighborhood mask.
    Unlike AttentionPairBias, `z` is provided in sequence-local blocks.

    Implements AF3 Algorithm 24.
    """

    def __init__(
        self,
        c_q: int,
        c_k: int,
        c_v: int,
        c_s: int,
        c_z: int,
        c_hidden: int,
        no_heads: int,
        n_query: int | None = None,
        n_key: int | None = None,
        gating: bool = True,
        inf=1e9,
        linear_init_params: ConfigDict | None = lin_init.diffusion_att_pair_bias_init,
    ):
        """
        Args:
            c_q:
                Input dimension of query data
            c_k:
                Input dimension of key data
            c_v:
                Input dimension of value data
            c_s:
                Single activation channel dimension
            c_z:
                Pair activation channel dimension
            c_hidden:
                Per-head hidden dimension
            no_heads:
                Number of attention heads
            n_query:
                Number of queries (block height). If provided, inputs are split into
                q/k blocks of n_query and n_key prior to attention.
            n_key:
                Number of keys (block width). If provided, inputs are split into
                q/k blocks of n_query and n_key prior to attention.
            gating:
                Whether the output should be gated using query data
            inf:
                Large constant used to create mask for attention logits
            linear_init_params:
                Linear layer initialization parameters
        """
        super().__init__()

        self.c_q = c_q
        self.c_s = c_s
        self.c_z = c_z
        self.inf = inf

        self.n_query = n_query
        self.n_key = n_key

        self.layer_norm_a_q = AdaLN(
            c_a=self.c_q, c_s=self.c_s, linear_init_params=linear_init_params.ada_ln
        )
        self.layer_norm_a_k = AdaLN(
            c_a=self.c_q, c_s=self.c_s, linear_init_params=linear_init_params.ada_ln
        )

        self.linear_ada_out = Linear(
            self.c_s, self.c_q, **linear_init_params.linear_ada_out
        )

        self.linear_z = Linear(self.c_z, no_heads, **linear_init_params.linear_z)

        self.mha = Attention(
            c_q=c_q,
            c_k=c_k,
            c_v=c_v,
            c_hidden=c_hidden,
            no_heads=no_heads,
            gating=gating,
            linear_init_params=linear_init_params.mha,
        )

        self.sigmoid = nn.Sigmoid()

    def _prep_block_inputs(
        self,
        a: torch.Tensor,
        z: torch.Tensor,
        mask: torch.Tensor,
        atom_block_cache: AtomBlockCache | None = None,
        mask_bias: torch.Tensor | None = None,
        use_high_precision_attention: bool = False,
    ) -> tuple:
        """
        Args:
            a:
                [*, N, C_q] Token or atom-level embedding
            z:
                [*, N_blocks, N_query, N_key, C_z] Blocked pair embedding
            mask:
                [*, N] Mask for token or atom-level embedding
            atom_block_cache:
                Optional precomputed AtomBlockCache
            mask_bias:
                Optional precomputed [*, N_blocks, 1, N_query, N_key] mask bias
            use_high_precision_attention:
                Whether attention accumulates in float32

        Returns:
            a_query:
                [*, N_blocks, N_query, C_q] Query blocks
            a_key:
                [*, N_blocks, N_key, C_q] Key blocks
            biases:
                List containing the attention mask with shape
                [*, N_blocks, 1, N_query, N_key] and projected pair bias with
                shape [*, N_blocks, no_heads, N_query, N_key]
        """
        a_query, a_key, mask = convert_single_rep_to_blocks(
            ql=a,
            n_query=self.n_query,
            n_key=self.n_key,
            atom_mask=mask,
            atom_block_cache=atom_block_cache,
            compute_pair_mask=mask_bias is None,
        )

        if mask_bias is None and mask is not None:
            # Compute mask bias in float32 when attention runs in high precision,
            # and clamp in float16 so fully-masked rows never overflow to -inf/NaN.
            if use_high_precision_attention or a.dtype == torch.float32:
                mask_bias = (self.inf * (mask.float() - 1))[..., None, :, :]
            elif a.dtype == torch.float16:
                safe_inf = min(float(self.inf), 60000.0)
                mask_bias = (safe_inf * (mask - 1))[..., None, :, :]
            else:
                mask_bias = (self.inf * (mask - 1))[..., None, :, :]

        biases = [mask_bias] if mask_bias is not None else []

        # [*, N_blocks, N_query, N_key, no_heads]
        z = self.linear_z(z)

        # [*, N_blocks, no_heads, N_query, N_key]
        z = permute_final_dims(z, [2, 0, 1])

        biases.append(z)

        return a_query, a_key, biases

    def _forward_triton(
        self,
        a: torch.Tensor,
        z: torch.Tensor,
        s: torch.Tensor,
        mask: torch.Tensor,
        n_query: int,
        n_key: int,
        use_high_precision_attention: bool,
        atom_block_cache: AtomBlockCache | None,
    ) -> torch.Tensor:
        batch_dims = a.shape[:-2]
        n_atom = a.shape[-2]
        no_heads = self.mha.no_heads
        c_hidden = self.mha.c_hidden

        if atom_block_cache is None:
            cache_mask = (
                mask
                if len(mask.shape[:-1]) == len(batch_dims)
                else mask.expand(*batch_dims, -1)
            )
            atom_block_cache = build_atom_block_cache(
                atom_mask=cache_mask, n_query=n_query, n_key=n_key
            )

        # Run AdaLN and Q/K/V projections on unblocked [*, N_atom, C] tensors so K/V
        # projections operate on N_atom rows instead of ~4x larger key blocks.
        a_q_u = self.layer_norm_a_q(a, s)
        a_k_u = self.layer_norm_a_k(a, s)

        q_u = self.mha.linear_q(a_q_u).view(*batch_dims, n_atom, no_heads, c_hidden)
        k_u = self.mha.linear_k(a_k_u).view(*batch_dims, n_atom, no_heads, c_hidden)
        v_u = self.mha.linear_v(a_k_u).view(*batch_dims, n_atom, no_heads, c_hidden)
        z_bias = self.linear_z(z)

        zero_a = a.new_zeros((1, self.c_q))
        zero_s = s.new_zeros((1, self.c_s))
        pad_ak = self.layer_norm_a_k(zero_a, zero_s)
        k_pad = self.mha.linear_k(pad_ak).view(no_heads, c_hidden)
        v_pad = self.mha.linear_v(pad_ak).view(no_heads, c_hidden)

        if not torch.is_grad_enabled():
            o_u = triton_cross_attention_infer(
                q=q_u,
                k=k_u,
                v=v_u,
                k_pad=k_pad,
                v_pad=v_pad,
                z_bias=z_bias,
                atom_mask_q=atom_block_cache.atom_mask_q,
                atom_mask_k=atom_block_cache.atom_mask_k,
                key_block_idxs=atom_block_cache.key_block_idxs,
                invalid_mask=atom_block_cache.invalid_mask,
                batch_dims=batch_dims,
                n_query=n_query,
                n_key=n_key,
                inf=self.inf,
                use_high_precision=use_high_precision_attention,
            ).reshape(*batch_dims, n_atom, no_heads * c_hidden)
        else:
            q_blk = torch.nn.functional.pad(
                q_u,
                (0, 0, 0, 0, 0, atom_block_cache.pad_len_right_q),
                value=0.0,
            ).reshape(
                *batch_dims,
                atom_block_cache.num_blocks,
                n_query,
                no_heads,
                c_hidden,
            )

            kv_u = torch.stack([k_u, v_u], dim=-3).reshape(
                *batch_dims, n_atom, 2 * no_heads * c_hidden
            )
            kv_blk = gather_key_blocks(
                ql=kv_u,
                key_block_idxs=atom_block_cache.key_block_idxs,
                invalid_mask=atom_block_cache.invalid_mask,
                zero_invalid=False,
            )
            if atom_block_cache.has_invalid_keys is None:
                atom_block_cache.has_invalid_keys = bool(
                    atom_block_cache.invalid_mask.any().item()
                )
            if atom_block_cache.has_invalid_keys:
                kv_pad = torch.stack([k_pad, v_pad], dim=0).reshape(-1)
                inv_exp = atom_block_cache.invalid_mask.expand(
                    *batch_dims, atom_block_cache.num_blocks, n_key
                ).unsqueeze(-1)
                kv_blk = torch.where(inv_exp, kv_pad, kv_blk)

            k_blk, v_blk = kv_blk.view(
                *batch_dims,
                atom_block_cache.num_blocks,
                n_key,
                2,
                no_heads,
                c_hidden,
            ).unbind(dim=-3)

            o_blk = triton_cross_attention_train(
                q=q_blk,
                k=k_blk,
                v=v_blk,
                z_bias=z_bias,
                atom_mask_q=atom_block_cache.atom_mask_q,
                atom_mask_k=atom_block_cache.atom_mask_k,
                batch_dims=batch_dims,
                inf=self.inf,
                use_high_precision=use_high_precision_attention,
            )
            o_u = o_blk.reshape(*batch_dims, -1, no_heads * c_hidden)[..., :n_atom, :]

        if self.mha.linear_g is not None:
            o_u = o_u * self.mha.sigmoid(self.mha.linear_g(a_q_u))

        a_out = self.mha.linear_o(o_u)
        a_out = self.sigmoid(self.linear_ada_out(s)) * a_out
        return cast(torch.Tensor, a_out)

    def forward(
        self,
        a: torch.Tensor,
        z: torch.Tensor,
        s: torch.Tensor,
        mask: torch.Tensor | None = None,
        use_high_precision_attention: bool = False,
        mask_bias: torch.Tensor | None = None,
        atom_block_cache: AtomBlockCache | None = None,
        s_blocks: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Args:
            a:
                [*, N, C_q] Token or atom-level embedding
            z:
                [*, N_blocks, N_query, N_key, C_z] Blocked pair embedding
            s:
                [*, N, C_s] Single embedding. Used in AdaLN.
            mask:
                [*, N] Mask for token or atom-level embedding
            use_high_precision_attention:
                Whether to run attention in high precision
            mask_bias:
                Optional precomputed [*, N_blocks, 1, N_query, N_key] mask bias
            atom_block_cache:
                Optional precomputed AtomBlockCache
            s_blocks:
                Optional pre-blocked (s_q, s_k) tuple
        Returns:
            [*, N, C_q] attention updated token or atom-level embedding
        """
        batch_dims = a.shape[:-2]
        n_atom, n_dim = a.shape[-2:]

        if mask is None:
            # [*, N]
            mask = a.new_ones(
                a.shape[:-1],
            )

        n_query = self.n_query
        n_key = self.n_key
        has_external_mask_bias = mask_bias is not None
        if (
            n_query is not None
            and n_key is not None
            and is_triton_cross_attn_eligible(
                a=a,
                n_atom=n_atom,
                n_query=n_query,
                n_key=n_key,
                c_hidden=self.mha.c_hidden,
                has_external_mask_bias=has_external_mask_bias,
            )
        ):
            return self._forward_triton(
                a=a,
                z=z,
                s=s,
                mask=mask,
                n_query=n_query,
                n_key=n_key,
                use_high_precision_attention=use_high_precision_attention,
                atom_block_cache=atom_block_cache,
            )

        a_q, a_k, biases = self._prep_block_inputs(
            a=a,
            z=z,
            mask=mask,
            atom_block_cache=atom_block_cache,
            mask_bias=mask_bias,
            use_high_precision_attention=use_high_precision_attention,
        )

        if s_blocks is not None:
            s_q, s_k = s_blocks
        else:
            s_q, s_k, _ = convert_single_rep_to_blocks(
                ql=s,
                n_query=self.n_query,
                n_key=self.n_key,
                atom_mask=mask,
                atom_block_cache=atom_block_cache,
                compute_pair_mask=False,
            )
        a_q = self.layer_norm_a_q(a_q, s_q)
        a_k = self.layer_norm_a_k(a_k, s_k)

        a = self.mha(
            q_x=a_q,
            kv_x=a_k,
            biases=biases,
            use_high_precision=use_high_precision_attention,
        )

        # Convert back to unpadded and flattened atom representation
        # [*, N_blocks, N_query, c_atom] -> [*, N_atom, c_atom]
        a = a.reshape((*batch_dims, -1, n_dim))[..., :n_atom, :]

        a = self.sigmoid(self.linear_ada_out(s)) * a

        return a
