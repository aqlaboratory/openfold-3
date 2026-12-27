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

"""
Diffusion module. Implements the algorithms in section 3.7 of the
Supplementary Information.
"""

import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

import openfold3.core.config.default_linear_init_config as lin_init
from openfold3.core.model.layers.diffusion_conditioning import DiffusionConditioning
from openfold3.core.model.layers.diffusion_transformer import DiffusionTransformer
from openfold3.core.model.layers.sequence_local_atom_attention import (
    AtomAttentionDecoder,
    AtomAttentionEncoder,
)
from openfold3.core.model.primitives import LayerNorm, Linear

# Re-exported from a lightweight module so that data-pipeline imports do not pull
# in the heavy model stack (e.g. cuequivariance). See augmentation.py / issue #268.
from openfold3.core.model.structure.augmentation import (  # noqa: F401
    centre_random_augmentation,
)
from openfold3.core.model.structure.pocket_constraints import (
    _batch_scalar,
    _build_pocket_sampling_seeds,
    _feature_mask,
    _pocket_sampling_enabled,
)
from openfold3.core.utils.atomize_utils import token_atom_gather_index

logger = logging.getLogger(__name__)


@dataclass
class DiffusionRolloutCache:
    """t-independent tensors reused across denoising steps.

    A None field means the consumer computes that value itself each step.
    """

    zij: torch.Tensor | None = None
    atom_pair_term: torch.Tensor | None = None
    pair_bias: list[torch.Tensor] | None = None


# Move this somewhere else?
def create_noise_schedule(
    no_rollout_steps: float,
    sigma_data: float,
    s_max: float,
    s_min: float,
    p: int,
    dtype: torch.dtype,
    device: torch.device,
):
    """
    Implements AF3 noise schedule (Page 24).

     Args:
        no_rollout_steps:
            Number of diffusion rollout steps
        sigma_data:
            Constant determined by data variance
        s_max:
            Maximum standard deviation of noise
        s_min:
            Minimum standard deviation of noise
        p:
            Constant controlling the extent steps near s_min are shortened
            at the cost of longer steps near s_max
        dtype:
            Dtype of noise schedule
        device:
            Device of noise schedule
    Returns:
        Noise schedule
    """
    t = (
        torch.arange(0, 1 + no_rollout_steps, dtype=dtype, device=device)
        / no_rollout_steps
    )
    return (
        sigma_data * (s_max ** (1 / p) + t * (s_min ** (1 / p) - s_max ** (1 / p))) ** p
    )


class DiffusionModule(nn.Module):
    """
    Implements AF3 Algorithm 20.
    """

    def __init__(self, config):
        """
        Args:
            config:
                Configuration dictionary for diffusion module
        """
        super().__init__()
        self.c_s = config.diffusion_module.c_s
        self.c_token = config.diffusion_module.c_token
        self.sigma_data = config.diffusion_module.sigma_data

        self.diffusion_conditioning = DiffusionConditioning(
            **config.diffusion_conditioning
        )

        self.atom_attn_enc = AtomAttentionEncoder(
            **config.atom_attn_enc, add_noisy_pos=True
        )

        diff_mod_init = config.diffusion_module.get(
            "linear_init_params", lin_init.diffusion_module_init
        )

        self.layer_norm_s = LayerNorm(self.c_s, create_offset=False)
        self.linear_s = Linear(
            self.c_s,
            self.c_token,
            **diff_mod_init.linear_s,
        )

        self.diffusion_transformer = DiffusionTransformer(
            **config.diffusion_transformer
        )

        self.layer_norm_a = LayerNorm(self.c_token, create_offset=False)

        self.atom_attn_dec = AtomAttentionDecoder(**config.atom_attn_dec)

        # Inference-only, and it costs ``3.00U`` at production shapes, so it is
        # opt-in. See ``prepare_cache``.
        self.cache_pair_bias = config.diffusion_module.get("cache_pair_bias", False)

    def prepare_cache(
        self,
        batch: dict,
        zij_trunk: torch.Tensor,
        use_conditioning: bool,
        chunk_size: int | None = None,
        mask: torch.Tensor | None = None,
    ) -> DiffusionRolloutCache:
        """t-independent tensors reused across denoising steps.

        Pair conditioning and everything projected from it depend only on the
        trunk pair representation. Add later caches here, not at the sampler.
        Only the sampler calls this. Training leaves ``cache`` empty and runs
        pair conditioning inside the step.

        The atom encoder's pair term is always cached: it is ``0.15U`` and
        removes the only per-step use of ``zij`` inside the atom stack.

        The per-block attention bias is opt-in at ``3.00U`` for 24 blocks,
        because that is anti-scalable for the low-memory path. Exactly one of
        ``zij`` and ``pair_bias`` is set:

        - bias cache off: the transformer reads ``zij`` every step
          (``zij`` + ``atom_pair_term`` = ``1.15U``).
        - bias cache on: the transformer reads ``pair_bias``, which already
          includes the token-mask bias, so ``zij`` is left unset
          (``atom_pair_term`` + ``pair_bias`` = ``3.15U``).
        """
        zij = self.diffusion_conditioning.condition_pair(
            batch=batch,
            zij_trunk=zij_trunk,
            use_conditioning=use_conditioning,
            chunk_size=chunk_size,
        )
        cache = DiffusionRolloutCache(
            atom_pair_term=self.atom_attn_enc.project_atom_pair_term(
                batch=batch, zij_trunk=zij
            ),
        )
        if self.cache_pair_bias:
            # The token mask is fixed for the whole rollout, so folding its
            # additive bias in here removes a per-block sum on every step.
            cache.pair_bias = self.diffusion_transformer.prepare_pair_bias_cache(
                self.diffusion_transformer.layer_norm_z(zij),
                mask=mask,
            )
        else:
            cache.zij = zij
        return cache

    def forward(
        self,
        batch: dict,
        xl_noisy: torch.Tensor,
        token_mask: torch.Tensor,
        atom_mask: torch.Tensor,
        t: torch.Tensor,
        si_input: torch.Tensor,
        si_trunk: torch.Tensor,
        zij_trunk: torch.Tensor,
        use_conditioning: bool,
        chunk_size: int | None = None,
        use_deepspeed_evo_attention: bool = False,
        use_cueq_triangle_kernels: bool = False,
        use_triton_triangle_kernels: bool = False,
        use_lma: bool = False,
        use_high_precision_attention: bool = False,
        _mask_trans: bool = True,
        cache: DiffusionRolloutCache | None = None,
    ) -> torch.Tensor:
        """
        Args:
            batch:
                Feature dictionary
            xl_noisy:
                [*, N_atom, 3] Noisy atom positions
            token_mask:
                [*, N_token] Token mask
            atom_mask:
                [*, N_atom] Atom mask. In the training step this is the
                ground truth mask, but in the mini/full rollout this is
                the padding mask.
            t:
                [*] Noise level at a diffusion step
            si_input:
                [*, N_token, c_s_input] Input embedding
            si_trunk:
                [*, N_token, c_s] Single representation
            zij_trunk:
                [*, N_token, c_s] Pair representation
            use_conditioning:
                Whether to condition with the trunk representations
            chunk_size:
                Inference-time subbatch size
            use_deepspeed_evo_attention:
                Whether to use DeepSpeed Evo Attention kernel
            use_triton_triangle_kernels:
                Whether to use Triton triangle attention kernel
            use_lma:
                Whether to use LMA
            use_high_precision_attention:
                Whether to run attention in high precision
            _mask_trans:
                Whether to mask the output of the transition layer
            cache:
                Output of ``prepare_cache``. Training omits this and pair
                conditioning runs inside ``diffusion_conditioning``. ``zij`` is
                absent when ``pair_bias`` already holds that projection.
        Returns:
            [*, N_atom, 3] Denoised atom positions
        """
        if cache is None:
            si, zij = self.diffusion_conditioning(
                batch=batch,
                t=t,
                si_input=si_input,
                si_trunk=si_trunk,
                zij_trunk=zij_trunk,
                use_conditioning=use_conditioning,
                chunk_size=chunk_size,
            )
            atom_pair_term = None
            pair_bias = None
        else:
            zij = cache.zij
            atom_pair_term = cache.atom_pair_term
            pair_bias = cache.pair_bias
            si = self.diffusion_conditioning.condition_single(
                batch=batch,
                t=t,
                si_input=si_input,
                si_trunk=si_trunk,
                use_conditioning=use_conditioning,
            )

        xl_noisy = xl_noisy * atom_mask[..., None]

        rl_noisy = xl_noisy / torch.sqrt(t[..., None, None] ** 2 + self.sigma_data**2)

        # Note: These modules are not memory-intensive compared to other parts of the
        # model (i.e. TemplateStack) so chunking is unnecessary for now.
        ai, ql, cl, plm = self.atom_attn_enc(
            batch=batch,
            rl=rl_noisy,
            si_trunk=si_trunk,
            zij_trunk=zij,  # Use conditioned trunk representation
            atom_pair_term=atom_pair_term,
            use_high_precision_attention=use_high_precision_attention,
        )

        ai = ai + self.linear_s(self.layer_norm_s(si))

        ai = self.diffusion_transformer(
            a=ai,
            s=si,
            z=zij,
            mask=token_mask,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            use_triton_triangle_kernels=use_triton_triangle_kernels,
            use_lma=use_lma,
            use_high_precision_attention=use_high_precision_attention,
            _mask_trans=_mask_trans,
            pair_bias_cache=pair_bias,
        )

        ai = self.layer_norm_a(ai)

        rl_update = self.atom_attn_dec(
            batch=batch,
            ai=ai,
            ql=ql,
            cl=cl,
            plm=plm,
            use_high_precision_attention=use_high_precision_attention,
        )

        xl_out = (
            self.sigma_data**2
            / (self.sigma_data**2 + t[..., None, None] ** 2)
            * xl_noisy
            + self.sigma_data
            * t[..., None, None]
            / torch.sqrt(self.sigma_data**2 + t[..., None, None] ** 2)
            * rl_update
        )

        xl_out = xl_out * atom_mask[..., None]

        return xl_out


# One capture stream per device, reused by every rollout. cuBLAS workspaces are
# cached per stream, so a new stream per rollout grew memory on every prediction.
_CAPTURE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def _capture_stream(device: torch.device) -> torch.cuda.Stream:
    if device not in _CAPTURE_STREAMS:
        _CAPTURE_STREAMS[device] = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]
    return _CAPTURE_STREAMS[device]


class _DiffusionStepGraph:
    """A ``DiffusionModule`` call captured once and replayed with a CUDA graph.

    Within one rollout only the noisy positions and the noise level change from
    step to step. Everything else (features, trunk representations, flags) is
    captured by reference, so only ``xl_noisy`` and ``t`` are copied into static
    buffers before each replay. The random augmentation and noise stay outside
    the graph, in the eager loop, so the RNG stream is unchanged.

    The graph reads the captured tensors by address: it is only valid while they
    are alive and unmodified, i.e. for the rollout it was built in.
    """

    def __init__(
        self,
        diffusion_module: DiffusionModule,
        step_kwargs: dict[str, Any],
        xl_noisy: torch.Tensor,
        t: torch.Tensor,
    ):
        self._device = xl_noisy.device
        self._step_kwargs = step_kwargs
        self._static_xl_noisy = xl_noisy.clone()
        self._static_t = t.clone()

        with torch.cuda.device(self._device):
            # Warm up on a side stream, as recommended for graph capture. This
            # runs the one-off work that cannot be captured (chunk size tuning,
            # lazily built caches) and is discarded: every step is served by the
            # graph. The same stream, on the inputs' device, is used to capture.
            stream = _capture_stream(self._device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                diffusion_module(
                    xl_noisy=self._static_xl_noisy, t=self._static_t, **step_kwargs
                )
            torch.cuda.current_stream().wait_stream(stream)

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream):
                self._static_out: torch.Tensor = diffusion_module(
                    xl_noisy=self._static_xl_noisy, t=self._static_t, **step_kwargs
                )

    def __call__(self, xl_noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        self._static_xl_noisy.copy_(xl_noisy)
        self._static_t.copy_(t)
        with torch.cuda.device(self._device):
            self._graph.replay()
        # The next replay overwrites this buffer; the rollout consumes it first.
        return self._static_out


def _cuda_graph_unsupported_reason(
    xl: torch.Tensor, use_deepspeed_evo_attention: bool
) -> str | None:
    """Why the diffusion step cannot be graphed here, or None if it can."""
    if xl.device.type != "cuda":
        return f"device is {xl.device.type}, not cuda"
    if torch.is_grad_enabled():
        return "autograd is enabled"
    if torch.compiler.is_compiling():
        return "running under torch.compile"
    if torch.cuda.is_current_stream_capturing():
        return "already inside a CUDA graph capture"
    if use_deepspeed_evo_attention:
        # The DS4Sci kernel launches on the legacy default stream.
        return "DeepSpeed evo attention cannot be captured"
    return None


def _cuda_graph_batch(batch: dict[str, Any]) -> dict[str, Any] | None:
    """The features the graphed step reads, or None if it cannot be graphed.

    Precomputes, once per rollout, the data-dependent parts of the step that
    would otherwise sync the device on every step.
    """
    cyclic_mask = batch.get("cyclic_mask")
    if cyclic_mask is not None and cyclic_mask.any():
        # Cyclic relative positions are built with data-dependent indexing.
        return None
    # Without cyclic chains, an absent mask gives the same relative positions,
    # and the check above is not repeated on every step.
    graph_batch = {k: v for k, v in batch.items() if k != "cyclic_mask"}
    graph_batch["token_atom_index"] = token_atom_gather_index(
        batch["num_atoms_per_token"], n_atom=batch["atom_mask"].shape[-1]
    )
    return graph_batch


class SampleDiffusion(nn.Module):
    """
    Implements AF3 Algorithm 18.
    """

    def __init__(
        self,
        gamma_0: float,
        gamma_min: float,
        noise_scale: float,
        step_scale: float,
        diffusion_module: DiffusionModule,
    ):
        """
        Args:
            gamma_0:
                Schedule controlling factor
            gamma_min:
                Minimum schedule threshold to apply schedule control
            noise_scale:
                Noise scaling factor
            step_scale:
                Step scaling factor
            diffusion_module:
                An instantiated DiffusionModule
        """
        super().__init__()
        self.gamma_0 = gamma_0
        self.gamma_min = gamma_min
        self.noise_scale = noise_scale
        self.step_scale = step_scale
        self.diffusion_module = diffusion_module

    def _sample_rollout(
        self,
        batch: dict,
        xl: torch.Tensor,
        atom_mask: torch.Tensor,
        si_input: torch.Tensor,
        si_trunk: torch.Tensor,
        zij_trunk: torch.Tensor,
        noise_schedule: torch.Tensor,
        start_step: int,
        use_conditioning: bool,
        chunk_size: int | None = None,
        use_deepspeed_evo_attention: bool = False,
        use_cueq_triangle_kernels: bool = False,
        use_triton_triangle_kernels: bool = False,
        use_lma: bool = False,
        use_high_precision_attention: bool = False,
        _mask_trans: bool = True,
        cache: DiffusionRolloutCache | None = None,
        step_graph: list[_DiffusionStepGraph] | None = None,
    ) -> torch.Tensor:
        """Run the standard OF3 denoising loop from a chosen schedule index.

        ``cache`` is built once by ``forward`` and shared by every rollout,
        including the pocket-sampling pass. If ``step_graph`` is a list, the
        denoising step is served by a CUDA graph held in it, captured on the
        first step if the list is empty. ``batch`` must then come from
        ``_cuda_graph_batch``.
        """
        step_kwargs = {
            "batch": batch,
            "token_mask": batch["token_mask"],
            "atom_mask": atom_mask,
            "si_input": si_input,
            "si_trunk": si_trunk,
            "zij_trunk": zij_trunk,
            "use_conditioning": use_conditioning,
            "chunk_size": chunk_size,
            "use_deepspeed_evo_attention": use_deepspeed_evo_attention,
            "use_cueq_triangle_kernels": use_cueq_triangle_kernels,
            "use_triton_triangle_kernels": use_triton_triangle_kernels,
            "use_lma": use_lma,
            "use_high_precision_attention": use_high_precision_attention,
            "_mask_trans": _mask_trans,
            "cache": cache,
        }

        # Same comparison as `c_tau > gamma_min` per step, read back once so the
        # loop does not sync the device on every step.
        use_gamma = (noise_schedule[1:] > self.gamma_min).tolist()
        for tau, c_tau in enumerate(noise_schedule[1:]):
            if tau < start_step:
                continue
            xl = centre_random_augmentation(xl=xl, atom_mask=atom_mask)

            gamma = self.gamma_0 if use_gamma[tau] else 0
            t = noise_schedule[tau] * (gamma + 1)
            noise = (
                self.noise_scale
                * torch.sqrt(t**2 - noise_schedule[tau] ** 2)
                * torch.randn_like(xl)
            )
            xl_noisy = xl + noise
            t = t.to(xl_noisy.device)

            if step_graph is None:
                xl_denoised = self.diffusion_module(
                    xl_noisy=xl_noisy, t=t, **step_kwargs
                )
            else:
                if not step_graph:
                    step_graph.append(
                        _DiffusionStepGraph(
                            self.diffusion_module, step_kwargs, xl_noisy=xl_noisy, t=t
                        )
                    )
                xl_denoised = step_graph[0](xl_noisy, t)

            delta = (xl_noisy - xl_denoised) / t
            dt = c_tau - t
            xl = xl_noisy + self.step_scale * dt * delta

        return xl

    def forward(
        self,
        batch: dict,
        si_input: torch.Tensor,
        si_trunk: torch.Tensor,
        zij_trunk: torch.Tensor,
        noise_schedule: torch.Tensor,
        no_rollout_samples: int,
        use_conditioning: bool = True,
        chunk_size: int | None = None,
        use_deepspeed_evo_attention: bool = False,
        use_cueq_triangle_kernels: bool = False,
        use_triton_triangle_kernels: bool = False,
        use_lma: bool = False,
        use_high_precision_attention: bool = False,
        _mask_trans: bool = True,
        use_cuda_graph: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            batch:
                Feature dictionary
            si_input:
                [*, N_token, c_s_input] Input embedding
            si_trunk:
                [*, N_token, c_s] Single representation
            zij_trunk:
                [*, N_token, N_token, c_z] Pair representation
            noise_schedule:
                [no_rollout_steps] Noise schedule
            no_rollout_samples:
                [no_rollout_samples] Number of samples to generate for rollout
            use_conditioning:
                Whether to condition with the trunk representations
            chunk_size:
                Inference-time subbatch size
            use_deepspeed_evo_attention:
                Whether to use DeepSpeed Evo Attention kernel
            use_triton_triangle_kernels:
                Whether to use Triton triangle attention kernel
            use_lma:
                Whether to use LMA
            use_high_precision_attention:
                Whether to run attention in high precision
            _mask_trans:
                Whether to mask the output of the transition layer
            use_cuda_graph:
                Capture the denoising step in a CUDA graph on the first step and
                replay it for the rest of the rollout. Falls back to the eager
                step where capture is not supported (CPU, autograd, compile,
                DeepSpeed evo attention, cyclic chains).
        Returns:
            [*, N_atom, 3] Sampled atom positions
        """
        atom_mask = batch["atom_mask"]
        batch_dim, num_atoms = atom_mask.shape[0], atom_mask.shape[-1]

        total_steps = len(noise_schedule) - 1

        xl = noise_schedule[0] * torch.randn(
            (batch_dim, no_rollout_samples, num_atoms, 3),
            device=atom_mask.device,
            dtype=atom_mask.dtype,
        )

        # One cache for every rollout in this call. The pocket pass reuses it
        # because the trunk pair, the token mask, and the block weights do not
        # change between the two loops.
        cache = self.diffusion_module.prepare_cache(
            batch=batch,
            zij_trunk=zij_trunk,
            use_conditioning=use_conditioning,
            chunk_size=chunk_size,
            mask=batch["token_mask"],
        )
        rollout_kwargs = {
            "batch": batch,
            "atom_mask": atom_mask,
            "si_input": si_input,
            "si_trunk": si_trunk,
            "zij_trunk": zij_trunk,
            "noise_schedule": noise_schedule,
            "use_conditioning": use_conditioning,
            "chunk_size": chunk_size,
            "use_deepspeed_evo_attention": use_deepspeed_evo_attention,
            "use_cueq_triangle_kernels": use_cueq_triangle_kernels,
            "use_triton_triangle_kernels": use_triton_triangle_kernels,
            "use_lma": use_lma,
            "use_high_precision_attention": use_high_precision_attention,
            "_mask_trans": _mask_trans,
            "cache": cache,
        }

        if use_cuda_graph:
            reason = _cuda_graph_unsupported_reason(
                xl, use_deepspeed_evo_attention=use_deepspeed_evo_attention
            )
            graph_batch = _cuda_graph_batch(batch) if reason is None else None
            if graph_batch is not None:
                rollout_kwargs["batch"] = graph_batch
                # Shared by both rollouts of pocket sampling; dropped on return.
                rollout_kwargs["step_graph"] = []
            else:
                logger.debug(
                    "Diffusion CUDA graph not used: %s", reason or "cyclic chains"
                )

        pocket_sampling_enabled = _pocket_sampling_enabled(batch)
        if pocket_sampling_enabled and batch_dim != 1:
            raise ValueError(
                "Pocket proposal/refinement currently supports one query per "
                "model batch"
            )

        xl = self._sample_rollout(xl=xl, start_step=0, **rollout_kwargs)

        if pocket_sampling_enabled:
            seed = _build_pocket_sampling_seeds(
                batch=batch,
                xl_base=xl.detach(),
                atom_mask=atom_mask,
                no_rollout_samples=no_rollout_samples,
            )
            pocket_sampling_start_frac = _batch_scalar(
                batch, "pocket_sampling_start_frac", float
            )
            pocket_sampling_jitter = _batch_scalar(
                batch, "pocket_sampling_ligand_jitter", float
            )
            pocket_sampling_start_step = max(
                0,
                min(
                    total_steps - 1,
                    int(round(pocket_sampling_start_frac * total_steps)),
                ),
            )
            lig_mask = _feature_mask(
                batch, atom_mask, "pocket_sampling_ligand_atom_mask"
            )
            lig = lig_mask[:, None, :, None]
            lig_jitter = pocket_sampling_jitter * torch.randn(
                (batch_dim, no_rollout_samples, 1, 3),
                device=atom_mask.device,
                dtype=atom_mask.dtype,
            )
            seed = torch.where(lig, seed + lig_jitter, seed)
            xl = seed + noise_schedule[pocket_sampling_start_step] * torch.randn_like(
                seed
            )
            logger.info(
                "[pocket_sampling] start_frac=%.3f start_step=%s/%s "
                "sigma=%.3g jitter=%.3g seed_proposals=%s",
                pocket_sampling_start_frac,
                pocket_sampling_start_step,
                total_steps,
                float(noise_schedule[pocket_sampling_start_step]),
                pocket_sampling_jitter,
                seed.shape[1],
            )
            xl = self._sample_rollout(
                xl=xl,
                start_step=pocket_sampling_start_step,
                **rollout_kwargs,
            )

        return xl
