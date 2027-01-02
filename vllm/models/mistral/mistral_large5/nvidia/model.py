# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-native Mistral Large 5 (ML5) model implementation for NVIDIA GPUs.

Implements ML5's hybrid architecture purely on vLLM's modeling, attention,
linear-attention, MoE, and quantization stacks:

- 3-stream wide residual connections (`WideResidualConnection` / `WideResidualReadout`)
  with fused write + next-read + RMSNorm + MXFP8 input quantization.
- Hybrid GDP linear-attention (`MistralGDPAttention`) and DSA sparse MQA
  (`MistralSparseMQAAttention` + `MistralLarge5Indexer`) blocks.
- Clamped squared-ReLU dense FFNs (`ClampedReLU2FeedForward`) and shortcut
  latent MoE (`MistralLatentMoE`) blocks.
- Consolidated Mistral sublayer weight loading with on-the-fly BF16 +
  `qscale_weight` -> MXFP8 + UE8M0 conversion.
- Multimodal Pixtral wrapper (`MistralLarge5ForConditionalGeneration`).
"""

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, ClassVar, NamedTuple, cast
from weakref import ref

import regex as re
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm import envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CompilationMode, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_VALUE_DTYPE,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsMambaPrefixCaching,
    SupportsPP,
)
from vllm.model_executor.models.pixtral import (
    PixtralDummyInputsBuilder,
    PixtralForConditionalGeneration,
    PixtralMultiModalProcessor,
    PixtralProcessingInfo,
    VisionLanguageAdapter,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    make_layers,
    maybe_prefix,
)
from vllm.models.mistral.common.layer_pattern import (
    MistralLarge5LayerSpec,
    blocks_of_sublayers,
    get_ml5_layer_specs,
)
from vllm.models.mistral.mistral_large5.nvidia.all_reduce_wide_residual import (
    is_fused_allreduce_wide_residual_enabled,
    warmup_fused_allreduce_wide_residual,
)
from vllm.models.mistral.mistral_large5.nvidia.gdp import MistralGDPAttention
from vllm.models.mistral.mistral_large5.nvidia.indexer import (
    packed_hybrid_block_size,
)
from vllm.models.mistral.mistral_large5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    ML5_MXFP4_MOE_METHODS,
)
from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
    RoutedMoEOverlap,
    _captures_whole_forward,
    make_routed_moe_stream,
)
from vllm.models.mistral.mistral_large5.nvidia.sp_residual import (
    LocalPrologue,
    SPResidual,
    gather_mxfp8,
    make_sp_residual,
    maybe_scatter_sublayer,
    sp_residual_ops,
    sp_shard,
)
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (
    MistralSparseMQAAttention,
    SparseMQAImpl,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (
    WideRead,
    WideReadResult,
    WideResidualConnection,
    WideResidualReadout,
    wide_reads,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)

if TYPE_CHECKING:
    from .rdna_handoff import DecodeReduction, MixedReduction

logger = init_logger(__name__)

_SUBLAYER_WEIGHT = re.compile(r"^layers\.(\d+)\.(.+)$")
_CONNECTION_LOGIT = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)
_VISION_ONLY_PREFIXES = (
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
)


def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Convert power-of-two FP32 MXFP8 scales into E8M0 uint8 exponents."""
    scale_f32 = scale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    if scale_f32.device.type == "cpu":
        # Positive normal power-of-two IEEE-754 float32 has sign=0, mantissa=0,
        # and biased exponent in [1, 254].
        assert torch.all((bits & 0x807FFFFF) == 0).item(), (
            "MXFP8 weight scales must be positive powers of 2"
        )
        exp = (bits >> 23) & 0xFF
        assert torch.all((exp >= 1) & (exp <= 254)).item(), (
            "MXFP8 scale exponent out of E8M0 range"
        )
        return exp.to(torch.uint8)
    # On accelerator, avoid per-tensor host syncs during 77k-tensor loads.
    return ((bits >> 23) & 0xFF).to(torch.uint8)


def quantize_weight_to_mxfp8(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16 weight using its FP32 or E8M0 uint8 block scale."""
    m, n = scale.shape
    assert weight.shape[0] % m == 0 and weight.shape[1] % n == 0, (
        f"Weight shape {tuple(weight.shape)} is not divisible by scale shape "
        f"{tuple(scale.shape)}"
    )
    if (
        weight.device.type == "cpu"
        and current_platform.is_cuda()
        and torch.cuda.is_initialized()
    ):
        device = torch.device("cuda", current_platform.current_device())
        weight = weight.to(device, non_blocking=True)
        scale = scale.to(device, non_blocking=True)
    elif scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)
    if scale.dtype == torch.uint8:
        e8m0 = scale
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        e8m0 = mxfp8_scale_exponents(scale)
        scale_f32 = scale
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.view(m, bm, n, bn) / scale_f32.view(m, 1, n, 1)).reshape_as(weight)
    finfo = torch.finfo(MXFP8_VALUE_DTYPE)
    qweight = scaled.clamp(finfo.min, finfo.max).to(MXFP8_VALUE_DTYPE)
    return qweight, e8m0


def dequantize_fp8_weight_to_bf16(
    weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dequantize an FP8 weight + block/tensor scale (FP32 or E8M0) to BF16."""
    if (
        weight.device.type == "cpu"
        and current_platform.is_cuda()
        and torch.cuda.is_initialized()
    ):
        device = torch.device("cuda", current_platform.current_device())
        weight = weight.to(device, non_blocking=True)
        scale = scale.to(device, non_blocking=True)
    elif scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)
    if scale.dtype == torch.uint8:
        scale_f32 = (scale.to(torch.int32) << 23).view(torch.float32)
    else:
        scale_f32 = scale.float()
    if scale_f32.ndim == 0 or scale_f32.numel() == 1:
        return (weight.float() * scale_f32).to(torch.bfloat16)
    m, n = scale_f32.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    deq = weight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return deq.reshape_as(weight).to(torch.bfloat16)


def _make_empty_wide_residual_intermediate_tensors_factory(
    hidden_size: int,
    num_residual_streams: int,
    residual_in_fp32: bool,
):
    width = hidden_size * num_residual_streams

    def make_empty_intermediate_tensors(
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        stream_dtype = torch.float32 if residual_in_fp32 else dtype
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, width), dtype=stream_dtype, device=device
                )
            }
        )

    return make_empty_intermediate_tensors


def _map_ml5_layer_subname(rest: str) -> str:
    """Map a Mistral consolidated per-sublayer parameter path to vLLM-native names."""
    conn_match = _CONNECTION_LOGIT.match(rest)
    if conn_match is not None:
        branch, kind = conn_match.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"

    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest.removeprefix("attention_norm.")
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest.removeprefix("ffn_norm.")
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest.removeprefix("shortcut_moe_pre_norm.")
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest.removeprefix("attention.wo.")
    if rest.startswith("attention."):
        return "self_attn." + rest.removeprefix("attention.")
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest.removeprefix("ffn.ffn.")
    if rest.startswith("feed_forward."):
        return "mlp." + rest.removeprefix("feed_forward.")
    if rest.startswith(
        (
            "gate.",
            "router_biases",
            "routed_expert_",
            "shared_experts.",
            "experts.",
        )
    ):
        return f"mlp.{rest}"
    return rest


def map_ml5_weight_name(name: str, sublayer_blocks: Sequence[int]) -> str | None:
    """Map a Mistral consolidated ML5 weight name to `MistralLarge5ForCausalLM`."""
    if name.startswith("mtp_") or ".image_tokens_fake_quantizer" in name:
        return None
    if name.startswith(_VISION_ONLY_PREFIXES):
        return None
    if name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
        return "model.embed_tokens.weight"
    if name == "norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    if name == "wide_residual_readout.read_logit":
        return "model.wide_residual_readout.read_logit"

    match = _SUBLAYER_WEIGHT.match(name)
    if match is not None:
        sublayer_idx = int(match.group(1))
        if sublayer_idx >= len(sublayer_blocks):
            raise ValueError(
                f"Sublayer index {sublayer_idx} in {name!r} exceeds pattern "
                f"length {len(sublayer_blocks)}"
            )
        block_idx = sublayer_blocks[sublayer_idx]
        mapped_rest = _map_ml5_layer_subname(match.group(2))
        return f"model.layers.{block_idx}.{mapped_rest}"

    return name


class _PendingMixer(NamedTuple):
    owner: ref[ForwardContext]
    main: torch.cuda.Stream
    src: torch.Tensor | None
    dst: torch.Tensor
    stage: str
    shortcut: torch.Tensor | None = None
    events: tuple[torch.cuda.Event, ...] = ()


class _MixerOverlap:
    def __init__(self, mlp: MistralLatentMoE, stream: torch.cuda.Stream) -> None:
        self.mlp = mlp
        self.stream = stream
        self.mixed: MixedReduction | None = None
        self.decode: DecodeReduction | None = None
        self.local_shared: bool | None = None
        self.pipeline = False
        self.route_key = ""
        self.gdp = False
        self.warm_rows: set[int] = set()
        self.pending: _PendingMixer | None = None

    def drain(self) -> None:
        if self.pending is None:
            return
        if (
            self.pending.owner() is not None
            or self.pending.main != torch.cuda.current_stream()
        ):
            raise RuntimeError("Unjoined mixer collective")
        # The previous forward was interrupted before its join.
        self.join()

    def check_owner(self, stage: str) -> None:
        if (
            self.pending is None
            or self.pending.owner() is not get_forward_context()
            or self.pending.main != torch.cuda.current_stream()
            or self.pending.stage != stage
        ):
            raise RuntimeError("Unexpected mixer collective")

    def launch(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        stage: str,
        comm,
        *,
        gather: bool = False,
        striped: bool = False,
        mixed: bool = False,
        shortcut: torch.Tensor | None = None,
    ) -> None:
        main = torch.cuda.current_stream()
        self.stream.wait_stream(main)
        # Keep main-stream buffers alive until the matching wait is enqueued.
        self.pending = _PendingMixer(
            ref(get_forward_context()), main, src, dst, stage, shortcut
        )
        try:
            if mixed:
                assert self.mixed is not None and not gather
                with torch.cuda.stream(self.stream):
                    ready = self.mixed.reduce(comm, src, dst)
                self.pending = self.pending._replace(events=ready)
            elif striped:
                assert gather and (src.size(0), dst.size(0)) in (
                    (2016, 8064),
                    (2048, 8192),
                )
                events = []
                for out, send in zip(dst.chunk(4), src.chunk(4), strict=True):
                    comm.all_gather(out, send, stream=self.stream)
                    events.append(self.stream.record_event())
                self.pending = self.pending._replace(events=tuple(events))
            elif gather:
                comm.all_gather(dst, src, stream=self.stream)
            elif (
                stage == "shared"
                and self.decode is not None
                and self.decode.supports(comm, src)
            ):
                with torch.cuda.stream(self.stream):
                    self.decode.reduce(comm, src, dst)
            else:
                comm.all_reduce(src, dst, stream=self.stream)
        except BaseException:
            self.join()
            raise

    def join(self) -> torch.Tensor:
        assert self.pending is not None
        pending = self.pending
        if pending.src is not None:
            pending.main.wait_stream(self.stream)
        self.pending = None
        return pending.dst


def _route_fork(
    shortcut: torch.Tensor, mixer_input: torch.Tensor, name: LayerNameType
) -> None:
    _fork_experts(shortcut, name)


def _fork_experts(
    shortcut: torch.Tensor,
    name: LayerNameType,
    qkv: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    ctx = get_forward_context()
    entry = ctx.no_compile_layers[_resolve_layer_name(name)]
    assert isinstance(entry, _MixerOverlap)
    entry.drain()
    rows = shortcut.size(0)
    if not 0 < rows <= 16 or not isinstance(ctx.attn_metadata, dict):
        return None
    metadata = ctx.attn_metadata.get(entry.route_key)
    if getattr(metadata, "num_prefills", None) != 0:
        return None
    if not entry.gdp:
        decode = getattr(metadata, "decode", None)
        if (
            decode is None
            or decode.requires_padding
            or getattr(metadata, "num_decode_tokens", None) != rows
        ):
            return None
    comm = getattr(get_tp_group().device_communicator, "pynccl_comm", None)
    capture = torch.cuda.is_current_stream_capturing()
    if not (
        entry.pipeline
        and comm is not None
        and not comm.disabled
        and _pynccl_only()
        and (not capture or (rows in entry.warm_rows and _captures_whole_forward()))
    ):
        return None
    main = torch.cuda.current_stream()
    src = shortcut.clone()
    entry.stream.wait_stream(main)
    projection = None
    if capture and rows in (3, 5, 6, 9, 12) and entry.gdp and qkv is not None:
        # Capture the mixer branch first so HIP schedules its RCCL reduction
        # on the mixer queue rather than behind the experts' W2.
        projection = torch.ops.vllm.rocm_unquantized_gemm(*qkv, None)
    entry.pending = _PendingMixer(ref(ctx), main, src, src, "experts")
    try:
        with torch.cuda.stream(entry.stream):
            inputs, logits = entry.mlp.routed_prologue(src, None)
            dst = entry.mlp.experts(inputs, logits)
        assert dst.shape == (rows, entry.mlp.latent_size) and dst.is_contiguous()
        entry.pending = entry.pending._replace(dst=dst)
        if not capture:
            # Warm hipBLASLt on this stream, but overlap only in full graphs.
            main.wait_stream(entry.stream)
            entry.warm_rows.add(rows)
    except BaseException:
        entry.join()
        raise
    return projection


def _route_fork_fake(
    shortcut: torch.Tensor, mixer_input: torch.Tensor, name: LayerNameType
) -> None:
    pass


# Order the fork before the mixer projections without writing their input.
direct_register_custom_op(
    op_name="ml5_route_fork",
    op_func=_route_fork,
    mutates_args=["mixer_input"],
    fake_impl=_route_fork_fake,
    tags=(torch.Tag.needs_exact_strides,),
)


def _mixer_routed(
    partial: torch.Tensor,
    shortcut: torch.Tensor,
    name: LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor]:
    entry = get_forward_context().no_compile_layers[_resolve_layer_name(name)]
    assert isinstance(entry, _MixerOverlap)
    mlp = entry.mlp
    tp = get_tp_group()
    comm = getattr(tp.device_communicator, "pynccl_comm", None)
    side = entry.stream
    if entry.pending is not None and entry.pending.stage == "experts":
        entry.check_owner("experts")
        pending = entry.pending
        try:
            if entry.decode is not None and entry.decode.supports(comm, partial):
                update = torch.empty_like(partial)
                entry.decode.reduce(comm, partial, update)
            else:
                update = tp.all_reduce(partial)
            routed = pending.dst
            assert comm is not None and not comm.disabled
            # Chain the reduction after both experts and the mixer reduction.
            # _byrow_fork joins it after the shared projection.
            entry.launch(
                routed, torch.empty_like(routed), "routed", comm, shortcut=pending.src
            )
        except BaseException:
            if entry.pending is not None:
                entry.join()
            raise
        return update, routed
    if entry.pipeline:
        entry.drain()
    if not partial.is_contiguous() or comm is None or comm.disabled:
        update = tp.all_reduce(partial)
        inputs, logits = mlp.routed_prologue(shortcut, None)
        return update, mlp.experts(inputs, logits)

    # Without a decode fork, keep expert scratch on the main stream.
    main = torch.cuda.current_stream()
    update = torch.empty_like(partial)
    side.wait_stream(main)
    comm.all_reduce(partial, update, stream=side)
    try:
        inputs, logits = mlp.routed_prologue(shortcut, None)
        routed = mlp.experts(inputs, logits)
    finally:
        main.wait_stream(side)
    if (
        entry.pipeline
        and routed.size(0) >= 1024
        and _pynccl_only()
        and not torch.cuda.is_current_stream_capturing()
    ):
        # Overlap the routed reduction with the residual read and shared projection.
        src = routed.contiguous()
        entry.launch(src, torch.empty_like(src), "routed", comm)
    return update, routed


def _shared_tp(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, rank: int, clamp_scale: float
) -> torch.Tensor:
    gemm = torch.ops.vllm.rocm_unquantized_gemm
    h = gemm(x, w1.chunk(4)[rank], None)
    h = torch.ops.vllm.mistral_large5_clamped_relu2(h, clamp_scale)
    return gemm(h, w2.chunk(4, dim=1)[rank], None)


def _pynccl_only() -> bool:
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )

    device = get_tp_group().device_communicator
    # Only bypass the dispatcher when PyNccl is the sole reduction backend.
    return (
        isinstance(device, CudaCommunicator)
        and not envs.VLLM_BATCH_INVARIANT
        and not envs.VLLM_USE_NCCL_SYMM_MEM
        and (device.fi_ar_comm is None or device.fi_ar_comm.disabled)
        and device.fi_pcie_ipc_ar_comm is None
        and device.symm_mem_comm is None
        and all(
            c is None or c.disabled
            for c in (device.ca_comm, device.qr_comm, device.aiter_ar_comm)
        )
    )


def _byrow(
    routed: torch.Tensor, x: torch.Tensor, name: LayerNameType
) -> tuple[torch.Tensor, torch.Tensor]:
    entry = get_forward_context().no_compile_layers[_resolve_layer_name(name)]
    assert isinstance(entry, _MixerOverlap)
    shared = entry.mlp.shared_experts
    tp = get_tp_group()
    rank = tp.rank_in_group
    comm = getattr(tp.device_communicator, "pynccl_comm", None)
    m = x.size(0)
    w1 = shared.w1.weight
    w2 = shared.w2.weight
    assert w1.shape == (4096, 3072) and w2.shape == (3072, 4096)
    assert x.dtype == w1.dtype == w2.dtype == torch.bfloat16
    by_row = m >= 1024 and m % 4 == 0
    decode = m in (4, 8, 12, 16) and routed.is_contiguous()
    if (by_row or decode) and comm is not None and not comm.disabled:
        if _pynccl_only():
            main = torch.cuda.current_stream()
            side = entry.stream
            a = torch.empty_like(routed, memory_format=torch.contiguous_format)
            src = routed.contiguous()
            side.wait_stream(main)
            comm.all_reduce(src, a, stream=side)
            try:
                if decode:
                    partial = _shared_tp(x, w1, w2, rank, shared.clamp_scale)
                else:
                    partial = shared(x.chunk(4)[rank])
            finally:
                main.wait_stream(side)
            if decode:
                return a, tp.all_reduce(partial)
        elif by_row:
            partial = shared(x.chunk(4)[rank])
            a = tp.all_reduce(routed)
        if by_row:
            assert partial.is_contiguous()
            b = torch.empty_like(x, memory_format=torch.contiguous_format)
            comm.all_gather(b, partial)
            return a, b
    y = _shared_tp(x, w1, w2, rank, shared.clamp_scale)
    if comm is None or comm.disabled:
        return tp.all_reduce(routed), tp.all_reduce(y)
    return torch.ops.vllm.ml5_reduce_pair(routed, y)


def _byrow_fork(
    routed: torch.Tensor, x: torch.Tensor, name: LayerNameType
) -> torch.Tensor:
    return _fork_shared(routed, x, name, striped=False)


def _fork_shared(
    routed: torch.Tensor,
    x: torch.Tensor,
    name: LayerNameType,
    *,
    striped: bool,
    gdp: bool = False,
) -> torch.Tensor:
    ctx = get_forward_context()
    entry = ctx.no_compile_layers[_resolve_layer_name(name)]
    assert isinstance(entry, _MixerOverlap)
    main = torch.cuda.current_stream()
    if entry.pending is None:
        a, b = _byrow(routed, x, name)
        entry.pending = _PendingMixer(ref(ctx), main, None, b, "shared")
        return a

    entry.check_owner("routed")
    tp = get_tp_group()
    rows = routed.size(0)
    gather = rows >= 1024 and rows % 4 == 0
    plan = entry.mixed if gdp else None
    try:
        comm = getattr(tp.device_communicator, "pynccl_comm", None)
        assert comm is not None and not comm.disabled
        shared = entry.mlp.shared_experts
        if (
            entry.local_shared
            and plan is not None
            and plan.local
            and plan.supports(comm, entry.stream, x)
        ):
            from .rdna_handoff import local_shared

            partial = local_shared(x, shared, tp.rank_in_group)
            gather = striped = True
            rows = 8192
        elif gather:
            partial = shared(x if striped else x.chunk(4)[tp.rank_in_group])
        else:
            partial = _shared_tp(
                x,
                shared.w1.weight,
                shared.w2.weight,
                tp.rank_in_group,
                shared.clamp_scale,
            )
    finally:
        a = entry.join()
    assert partial.is_contiguous()
    b = x.new_empty((rows, x.size(1)))
    mixed = False
    if plan is not None and rows >= 1024:
        if not plan.tested and ctx.attn_metadata is None and rows == 8192:
            plan.calibrate(comm, entry.stream)
        mixed = not gather and plan.supports(comm, entry.stream, partial)
    entry.launch(
        partial, b, "shared", comm, gather=gather, striped=striped, mixed=mixed
    )
    return a


def _byrow_fork_fake(
    routed: torch.Tensor, x: torch.Tensor, name: LayerNameType
) -> torch.Tensor:
    return torch.empty_like(routed)


def _byrow_join(projected: torch.Tensor, name: LayerNameType) -> torch.Tensor:
    ctx = get_forward_context()
    entry = ctx.no_compile_layers[_resolve_layer_name(name)]
    assert isinstance(entry, _MixerOverlap)
    entry.check_owner("shared")
    return entry.join()


def _byrow_join_fake(projected: torch.Tensor, name: LayerNameType) -> torch.Tensor:
    return torch.empty_like(projected)


direct_register_custom_op(
    op_name="ml5_byrow_fork", op_func=_byrow_fork, fake_impl=_byrow_fork_fake
)
direct_register_custom_op(
    op_name="ml5_byrow_join", op_func=_byrow_join, fake_impl=_byrow_join_fake
)


def _prepare_ffn(
    routed: torch.Tensor,
    streams: torch.Tensor,
    mixer: torch.Tensor,
    weights: list[torch.Tensor],
    name: LayerNameType,
) -> torch.Tensor:
    from .rdna_handoff import read_ffn

    entry = get_forward_context().no_compile_layers[_resolve_layer_name(name)]
    assert isinstance(entry, _MixerOverlap)
    if entry.pending is not None:
        entry.check_owner("routed")
    striped = (
        entry.pending is not None
        and not torch.cuda.is_current_stream_capturing()
        and (
            mixer.size(0) == 8064
            or (
                mixer.size(0) == 8192
                and entry.local_shared
                and entry.mixed is not None
                and 8192 in entry.mixed.output.rows
                and get_forward_context().attn_metadata is not None
                and entry.mixed.supports(
                    getattr(get_tp_group().device_communicator, "pynccl_comm", None),
                    entry.stream,
                    mixer,
                    stripe=True,
                )
            )
        )
    )
    if striped:
        # Keep exactly the same contiguous shared-expert GEMM on each rank.
        rank = get_tp_group().rank_in_group
        streams = streams.chunk(4)[rank]
        mixer = mixer.chunk(4)[rank]
    try:
        x = read_ffn(streams, mixer, weights)
    except BaseException:
        if entry.pending is not None:
            entry.join()
        raise
    return _fork_shared(routed, x, name, striped=striped, gdp=True)


def _project_gdp(
    routed: torch.Tensor,
    streams: torch.Tensor,
    mixer: torch.Tensor,
    weights: list[torch.Tensor],
    name: LayerNameType,
    next_route: LayerNameType,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from .rdna_handoff import read_gdp

    entry = get_forward_context().no_compile_layers[_resolve_layer_name(name)]
    assert isinstance(entry, _MixerOverlap)
    entry.check_owner("shared")
    pending = entry.pending
    assert pending is not None
    if pending.events:
        try:
            outputs = read_gdp(
                streams, mixer, routed, pending.dst, weights, pending.events
            )
        finally:
            entry.join()
    else:
        shared = entry.join()
        if (
            mixer.size(0) == 8192
            and entry.local_shared is None
            and entry.mixed is not None
            and entry.mixed.local
            and get_forward_context().attn_metadata is None
            and not torch.cuda.is_current_stream_capturing()
        ):
            entry.local_shared = entry.mixed.check_layer(
                entry.mlp.shared_experts, weights[6]
            )
        outputs = read_gdp(streams, mixer, routed, shared, weights, ())
    updated, normed, shortcut, projection = outputs
    if _resolve_layer_name(next_route):
        if projection is None:
            projection = _fork_experts(shortcut, next_route, (normed, weights[6]))
        else:
            _fork_experts(shortcut, next_route)
    if projection is None:
        projection = torch.ops.vllm.rocm_unquantized_gemm(normed, weights[6], None)
    return updated, normed, shortcut, projection


def _prepare_ffn_fake(routed, streams, mixer, weights, name):
    return torch.empty_like(routed)


def _project_gdp_fake(routed, streams, mixer, weights, name, next_route):
    rows = mixer.size(0)
    return (
        torch.empty_like(streams),
        torch.empty_like(mixer),
        mixer.new_empty((rows if len(weights) == 9 else 0, 3072)),
        mixer.new_empty((rows, 4608)),
    )


direct_register_custom_op(
    op_name="ml5_prepare_ffn", op_func=_prepare_ffn, fake_impl=_prepare_ffn_fake
)
direct_register_custom_op(
    op_name="ml5_project_gdp", op_func=_project_gdp, fake_impl=_project_gdp_fake
)


def _byrow_fake(
    routed: torch.Tensor, x: torch.Tensor, name: LayerNameType
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(routed), torch.empty_like(x)


direct_register_custom_op(op_name="ml5_byrow", op_func=_byrow, fake_impl=_byrow_fake)


def _mixer_routed_fake(
    partial: torch.Tensor, shortcut: torch.Tensor, name: LayerNameType
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(partial), shortcut.new_empty((shortcut.shape[0], 768))


direct_register_custom_op(
    op_name="ml5_mixer_routed", op_func=_mixer_routed, fake_impl=_mixer_routed_fake
)


class MistralLarge5DecoderLayer(nn.Module):
    """One fused ML5 wide-residual block: mixer (GDP or DSA) + optional FFN/MoE."""

    # Attached by `make_sp_residual` when local prologue is active.
    sp_residual_local_prologue: LocalPrologue | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        spec: MistralLarge5LayerSpec,
        layer_idx: int,
        topk_indices_buffer: torch.Tensor | None,
        fuse_wide_ar: bool,
        moe_side_stream: torch.cuda.Stream | None,
        mixer_stream: torch.cuda.Stream | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.fuse_wide_ar = fuse_wide_ar
        self.routed_moe_overlap: RoutedMoEOverlap | None = None
        num_streams = config.num_residual_streams
        max_forget = config.wide_residual_max_forget

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(num_streams, max_forget)

        self.post_attention_layernorm: RMSNorm | None = None
        self.ffn_wide_residual: WideResidualConnection | None = None
        self.mlp: MistralLatentMoE | ClampedReLU2FeedForward | None = None
        self.token_shared = False
        self.overlap_gather = False
        if spec.has_ffn:
            self.post_attention_layernorm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(num_streams, max_forget)
            if spec.is_moe:
                self.token_shared = (
                    mixer_stream is not None
                    and moe_side_stream is None
                    and not self.fuse_wide_ar
                    and vllm_config.parallel_config.decode_context_parallel_size == 4
                    and config.moe_intermediate_size * config.n_shared_experts == 4096
                    and envs.VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD
                )
                self.mlp = MistralLatentMoE(
                    vllm_config=vllm_config,
                    config=config,
                    prefix=f"{prefix}.mlp",
                    reduce_results=not self.fuse_wide_ar,
                    replicate_shared=self.token_shared,
                )
                if moe_side_stream is not None:
                    self.routed_moe_overlap = RoutedMoEOverlap.register(
                        self.mlp.experts,
                        moe_side_stream,
                        prefix,
                        vllm_config.compilation_config,
                        self.mlp.routed_prologue,
                        self.mlp.routed_epilogue,
                        self.mlp.latent_size,
                    )
                    if self.routed_moe_overlap is not None:
                        self.mlp.shared_experts.w2.reduce_results = False
            else:
                self.mlp = ClampedReLU2FeedForward(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    clamp_scale=config.activation_tanh_clamp_scale,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{prefix}.mlp",
                    reduce_results=not self.fuse_wide_ar,
                )

        mixer_reduce = self.routed_moe_overlap is None and not self.fuse_wide_ar
        self.mixer_overlap_name: str | None = None
        entry = None
        if (
            mixer_stream is not None
            and mixer_reduce
            and isinstance(self.mlp, MistralLatentMoE)
            and self.mlp.pair
        ):
            from vllm.compilation.breakable_cudagraph import (
                is_breakable_cudagraph_enabled,
            )
            from vllm.config import CUDAGraphMode

            compilation = vllm_config.compilation_config
            self.overlap_gather = (
                self.token_shared
                and compilation.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
                and not is_breakable_cudagraph_enabled(compilation)
            )
            self.mixer_overlap_name = f"{prefix}.mixer_overlap"
            context = vllm_config.compilation_config.static_forward_context
            assert self.mixer_overlap_name not in context
            entry = _MixerOverlap(self.mlp, mixer_stream)
            entry.pipeline = self.overlap_gather
            context[self.mixer_overlap_name] = entry
            mixer_reduce = False
        self.self_attn: MistralGDPAttention | MistralSparseMQAAttention
        if spec.is_linear_attention:
            self.self_attn = MistralGDPAttention(
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_attn",
                reduce_results=mixer_reduce,
            )
        else:
            assert topk_indices_buffer is not None, (
                "Sparse MQA layer requires a shared topk_indices_buffer"
            )
            self.self_attn = MistralSparseMQAAttention(
                vllm_config=vllm_config,
                config=config,
                topk_indices_buffer=topk_indices_buffer,
                has_indexer=spec.has_indexer,
                prefix=f"{prefix}.self_attn",
                reduce_results=mixer_reduce,
            )

        self.to_gdp = False
        self.projected = False
        self.next_route = ""
        self.route_early = False
        if entry is not None and entry.pipeline:
            if isinstance(self.self_attn, MistralGDPAttention):
                entry.gdp = True
                entry.route_key = self.self_attn.prefix
                self.route_early = True
            elif (
                self.self_attn.indexer is not None
                and self.self_attn.indexer.gather_query
                and vllm_config.cache_config.block_size % 64 == 0
            ):
                entry.route_key = self.self_attn.indexer.k_cache.prefix
                self.route_early = True

        # Populated by MistralLarge5Model to fuse this block's final write with
        # the next block's reads (or the final readout on the last block).
        self.next_wide_reads: Callable[[], tuple[WideRead, ...]] | None = None

    def sp_residual_mxfp8_readers(
        self,
    ) -> tuple[nn.Module | None, nn.Module | None]:
        """Single-reader MXFP8 projections for `sp_residual`'s local prologue."""
        mixer: nn.Module | None = None
        if (
            isinstance(self.self_attn, MistralSparseMQAAttention)
            and self.self_attn.indexer is None
        ):
            mixer = self.self_attn.qkv_proj
        ffn: nn.Module | None = None
        if isinstance(self.mlp, MistralLatentMoE):
            ffn = self.mlp.shared_experts.w1
        elif isinstance(self.mlp, ClampedReLU2FeedForward):
            ffn = self.mlp.w1
        return mixer, ffn

    def input_reads(self) -> tuple[WideRead, ...]:
        """Wide-residual reads consumed at the start of this block."""
        if isinstance(self.self_attn, MistralGDPAttention):
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
                self.self_attn.wqkv_gate,
            )
        elif self.self_attn.indexer is None:
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
                self.self_attn.qkv_proj,
                store_normed=False,
            )
        else:
            mixer_read = WideRead(
                self.attention_wide_residual,
                self.input_layernorm,
            )

        if isinstance(self.mlp, MistralLatentMoE):
            assert self.mlp.shortcut_wide_residual is not None
            assert self.mlp.shortcut_norm is not None
            shortcut_read = WideRead(
                self.mlp.shortcut_wide_residual,
                self.mlp.shortcut_norm,
                self.mlp.routed_expert_down_proj,
            )
            return (mixer_read, shortcut_read)
        return (mixer_read,)

    def forward(
        self,
        positions: torch.Tensor,
        residual_streams: torch.Tensor,
        block_input: tuple[WideReadResult, ...] | None = None,
        *,
        sp_residual: bool = False,
    ) -> tuple[torch.Tensor, tuple[WideReadResult, ...] | None]:
        num_tokens = positions.shape[-1]
        gather: Callable[[torch.Tensor], torch.Tensor] | None = None
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None
        local: LocalPrologue | None = None
        if sp_residual:
            gather, scatter = sp_residual_ops(num_tokens)
            local = self.sp_residual_local_prologue
            if local is not None and num_tokens < local.min_tokens:
                local = None
        reduce_update = self.fuse_wide_ar and not sp_residual
        overlap = self.routed_moe_overlap

        def reads_for(reads: tuple[WideRead, ...]) -> tuple[WideRead, ...]:
            if gather is None:
                return reads
            return tuple(WideRead(read.readout, read.norm) for read in reads)

        def stored_normed(result: WideReadResult) -> torch.Tensor:
            assert result[0] is not None, "SP residual reads store the normed rows"
            return result[0]

        if block_input is None:
            _, block_input = wide_reads(residual_streams, reads_for(self.input_reads()))

        normed: torch.Tensor | None
        linear_input: torch.Tensor | QuantizedActivation
        if gather is not None:
            normed_mixer = stored_normed(block_input[0])
            if local is not None and local.mxfp8_mixer:
                normed = None
                linear_input = gather_mxfp8(normed_mixer, num_tokens)
            else:
                gathered = gather(normed_mixer)
                normed = gathered
                linear_input = gathered
        else:
            normed, linear_input = block_input[0]

        quant_data: torch.Tensor | None = None
        quant_scale: torch.Tensor | None = None
        if overlap is not None and gather is not None:
            assert isinstance(self.mlp, MistralLatentMoE)
            layer_name = _encode_layer_name(overlap.name)
            overlap_shortcut, router_logits = self.mlp.sp_routed_prologue(
                stored_normed(block_input[1]),
                gather,
                local is not None and local.local_moe,
            )
            token = torch.ops.vllm.mistral_large5_routed_moe_fork_routed(
                overlap_shortcut, router_logits, layer_name
            )
        elif overlap is not None:
            layer_name = _encode_layer_name(overlap.name)
            normed_shortcut, overlap_down_proj_input = block_input[1]
            assert normed_shortcut is not None, "The router reads the normed shortcut"
            overlap_shortcut = normed_shortcut
            if isinstance(overlap_down_proj_input, QuantizedActivation):
                quant_data = overlap_down_proj_input.data
                quant_scale = overlap_down_proj_input.scale
            token = torch.ops.vllm.mistral_large5_routed_moe_fork(
                overlap_shortcut,
                linear_input.data
                if isinstance(linear_input, QuantizedActivation)
                else linear_input,
                quant_data,
                quant_scale,
                layer_name,
            )

        projected = self.projected and torch.compiler.is_compiling() and not sp_residual
        if (
            not projected
            and self.route_early
            and isinstance(linear_input, torch.Tensor)
        ):
            assert self.mixer_overlap_name is not None
            shortcut, _ = block_input[1]
            assert shortcut is not None
            torch.ops.vllm.ml5_route_fork(
                shortcut, linear_input, _encode_layer_name(self.mixer_overlap_name)
            )

        if isinstance(self.self_attn, MistralGDPAttention):
            assert normed is not None
            if projected:
                assert isinstance(linear_input, torch.Tensor)
                mixer_output = self.self_attn.forward_projected(normed, linear_input)
            else:
                mixer_output = self.self_attn(
                    positions, normed, qkv_gate_input=linear_input
                )
        else:
            mixer_output = self.self_attn(linear_input, normed_hidden_states=normed)

        early_routed: torch.Tensor | None = None
        if self.mixer_overlap_name is not None:
            assert scatter is None and overlap is None
            shortcut, down = block_input[1]
            assert shortcut is not None and not isinstance(down, QuantizedActivation)
            mixer_output, early_routed = torch.ops.vllm.ml5_mixer_routed(
                mixer_output, shortcut, _encode_layer_name(self.mixer_overlap_name)
            )

        if self.to_gdp and torch.compiler.is_compiling() and not sp_residual:
            assert early_routed is not None and self.next_wide_reads is not None
            assert isinstance(self.mlp, MistralLatentMoE)
            assert self.mixer_overlap_name is not None
            name = _encode_layer_name(self.mixer_overlap_name)
            attn = self.attention_wide_residual
            ffn = self.ffn_wide_residual
            assert ffn is not None and self.post_attention_layernorm is not None
            writes = [attn.retention_logit, attn.write_logit]
            reduced = torch.ops.vllm.ml5_prepare_ffn(
                early_routed,
                residual_streams,
                mixer_output,
                writes + [ffn.read_logit, self.post_attention_layernorm.weight],
                name,
            )
            routed = self.mlp.routed_epilogue(reduced, reduced=True)
            first, *other = self.next_wide_reads()
            assert isinstance(first.linear, LinearBase)
            weights = writes + [
                ffn.retention_logit,
                ffn.write_logit,
                first.readout.read_logit,
                first.norm.weight,
                first.linear.weight,
            ]
            if other:
                weights.extend([other[0].readout.read_logit, other[0].norm.weight])
            streams, mix, shortcut, qkv = torch.ops.vllm.ml5_project_gdp(
                routed,
                residual_streams,
                mixer_output,
                weights,
                name,
                _encode_layer_name(self.next_route),
            )
            if not other:
                return streams, ((mix, qkv),)
            return streams, ((mix, qkv), (shortcut, shortcut))

        connection = self.attention_wide_residual
        update = (
            maybe_scatter_sublayer(self.self_attn, mixer_output, scatter)
            if scatter is not None
            else mixer_output
        )
        if overlap is not None:
            torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                overlap_shortcut, mixer_output, layer_name, 1
            )
            if not reduce_update and scatter is None:
                update = tensor_model_parallel_all_reduce(update)
                if overlap.runs_side_all_reduce:
                    torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                        overlap_shortcut, update, layer_name, 2
                    )

        extra_update: torch.Tensor | None = None
        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            if gather is not None:
                ffn_read = WideRead(
                    self.ffn_wide_residual, self.post_attention_layernorm
                )
            else:
                ffn_w1 = (
                    self.mlp.shared_experts.w1
                    if isinstance(self.mlp, MistralLatentMoE)
                    else self.mlp.w1
                )
                ffn_read = WideRead(
                    self.ffn_wide_residual,
                    self.post_attention_layernorm,
                    ffn_w1,
                    store_normed=False,
                )
            residual_streams, (ffn_result,) = connection.write_and_read(
                residual_streams,
                update,
                None,
                (ffn_read,),
                reduce_update=reduce_update,
            )
            if overlap is not None and reduce_update and overlap.runs_side_all_reduce:
                torch.ops.vllm.mistral_large5_routed_moe_late_fork(
                    overlap_shortcut, residual_streams, layer_name, 2
                )
            if gather is not None:
                normed_ffn = stored_normed(ffn_result)
                ffn_input: torch.Tensor | QuantizedActivation = (
                    gather_mxfp8(normed_ffn, num_tokens)
                    if local is not None and local.mxfp8_ffn
                    else gather(normed_ffn)
                )
            else:
                ffn_input = ffn_result[1]
            connection = self.ffn_wide_residual
            if isinstance(self.mlp, MistralLatentMoE):
                if early_routed is not None:
                    if self.overlap_gather:
                        assert self.mixer_overlap_name is not None
                        routed_output = torch.ops.vllm.ml5_byrow_fork(
                            early_routed,
                            ffn_input,
                            _encode_layer_name(self.mixer_overlap_name),
                        )
                    elif self.token_shared:
                        assert self.mixer_overlap_name is not None
                        routed_output, shared_output = torch.ops.vllm.ml5_byrow(
                            early_routed,
                            ffn_input,
                            _encode_layer_name(self.mixer_overlap_name),
                        )
                    else:
                        shared_output = self.mlp.shared_experts(ffn_input)
                        routed_output, shared_output = torch.ops.vllm.ml5_reduce_pair(
                            early_routed, shared_output
                        )
                    routed_output = self.mlp.routed_epilogue(
                        routed_output, reduced=True
                    )
                    if self.overlap_gather:
                        assert self.mixer_overlap_name is not None
                        shared_output = torch.ops.vllm.ml5_byrow_join(
                            routed_output, _encode_layer_name(self.mixer_overlap_name)
                        )
                elif overlap is not None:
                    shared_output = self.mlp.shared_experts(ffn_input)
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            None,
                            None,
                            shared_output,
                            layer_name,
                            overlap.latent_size,
                        )
                        routed_output = self.mlp.routed_expert_norm(
                            scatter(routed_output)
                        )
                        routed_output, _ = self.mlp.routed_expert_up_proj(routed_output)
                    elif overlap.runs_side_all_reduce:
                        routed_output, shared_output = (
                            torch.ops.vllm.mistral_large5_routed_moe_join_ordered(
                                token,
                                overlap_shortcut,
                                quant_data,
                                quant_scale,
                                shared_output,
                                layer_name,
                                self.hidden_size,
                                not reduce_update,
                            )
                        )
                    else:
                        if not reduce_update:
                            shared_output = tensor_model_parallel_all_reduce(
                                shared_output
                            )
                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(
                            token,
                            overlap_shortcut,
                            quant_data,
                            quant_scale,
                            shared_output,
                            layer_name,
                            overlap.latent_size,
                        )
                        routed_output = self.mlp.routed_epilogue(
                            routed_output, reduced=False
                        )
                else:
                    use_local_moe = (
                        gather is not None and local is not None and local.local_moe
                    )
                    if gather is not None:
                        shortcut = stored_normed(block_input[1])
                        if not use_local_moe:
                            shortcut = gather(shortcut)
                        down_proj_input: torch.Tensor | QuantizedActivation = shortcut
                    else:
                        shortcut_opt, down_proj_input = block_input[1]
                        assert shortcut_opt is not None
                        shortcut = shortcut_opt
                    routed_output, shared_output = self.mlp(
                        ffn_input,
                        shortcut,
                        down_proj_input,
                        scatter=scatter,
                        gather_routed=gather if use_local_moe else None,
                    )
                    if scatter is not None:
                        shared_output = maybe_scatter_sublayer(
                            self.mlp.shared_experts, shared_output, scatter
                        )
                if reduce_update:
                    update, extra_update = shared_output, routed_output
                else:
                    update, extra_update = routed_output, shared_output
            else:
                update = self.mlp(ffn_input)
                if scatter is not None:
                    update = maybe_scatter_sublayer(self.mlp, update, scatter)

        if self.next_wide_reads is None:
            if reduce_update:
                update = tensor_model_parallel_all_reduce(update)
            if extra_update is not None:
                update = update + extra_update
            return connection.write(residual_streams, update), None
        return connection.write_and_read(
            residual_streams,
            update,
            extra_update,
            reads_for(self.next_wide_reads()),
            reduce_update=reduce_update,
        )


@support_torch_compile
class MistralLarge5Model(nn.Module, EagleModelMixin):
    """ML5 decoder trunk with wide-residual streams and hybrid GDP/DSA blocks."""

    sp_residual: SPResidual | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.layer_specs = get_ml5_layer_specs(config)
        self.num_residual_streams = config.num_residual_streams
        self.residual_in_fp32 = bool(getattr(config, "residual_in_fp32", False))

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.topk_indices_buffer: torch.Tensor | None = None
        if any(spec.use_sparse for spec in self.layer_specs):
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            self.topk_indices_buffer = torch.empty(
                max_tokens,
                config.index_topk,
                dtype=torch.int32,
                device=current_platform.device_type,
            )

        parallel_config = vllm_config.parallel_config
        fuse_wide_ar = is_fused_allreduce_wide_residual_enabled(
            config.hidden_size,
            tp_size=parallel_config.tensor_parallel_size,
            dcp_size=parallel_config.decode_context_parallel_size,
        )
        if fuse_wide_ar:
            fuse_wide_ar = warmup_fused_allreduce_wide_residual(
                hidden_size=config.hidden_size,
                num_streams=self.num_residual_streams,
                has_mxfp8=vllm_config.quant_config is not None,
            )
        moe_side_stream = make_routed_moe_stream(vllm_config)
        mixer_stream = None
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx1100

            if (
                on_gfx1100()
                and getattr(vllm_config.quant_config, "packed_routed_experts", False)
                and config.hidden_size == 3072
                and getattr(config, "moe_latent_size", None) == 768
                and vllm_config.model_config.dtype == torch.bfloat16
                and parallel_config.tensor_parallel_size == 4
                and parallel_config.data_parallel_size == 1
                and parallel_config.pipeline_parallel_size == 1
                and parallel_config.prefill_context_parallel_size == 1
                and not parallel_config.use_ubatching
                and not parallel_config.enable_expert_parallel
                and vllm_config.lora_config is None
            ):
                from .rdna_handoff import make_mixer_stream

                mixer_stream = make_mixer_stream(
                    parallel_config.decode_context_parallel_size
                )

        self.start_layer, self.end_layer, self.layers = make_layers(
            len(self.layer_specs),
            lambda prefix: MistralLarge5DecoderLayer(
                vllm_config=vllm_config,
                config=config,
                spec=self.layer_specs[int(prefix.rsplit(".", 1)[-1])],
                layer_idx=int(prefix.rsplit(".", 1)[-1]),
                topk_indices_buffer=self.topk_indices_buffer,
                fuse_wide_ar=fuse_wide_ar,
                moe_side_stream=moe_side_stream,
                mixer_stream=mixer_stream,
                prefix=prefix,
            ),
            prefix=maybe_prefix(prefix, "layers"),
        )

        if get_pp_group().is_last_rank:
            self.wide_residual_readout = WideResidualReadout(self.num_residual_streams)
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.wide_residual_readout = PPMissingLayer()
            self.norm = PPMissingLayer()

        # Wire cross-block wide-residual write+read fusion.
        mixed = None
        context = vllm_config.compilation_config.static_forward_context
        for idx in range(self.start_layer, self.end_layer - 1):
            cur_layer = cast(MistralLarge5DecoderLayer, self.layers[idx])
            next_layer = cast(MistralLarge5DecoderLayer, self.layers[idx + 1])
            cur_layer.next_wide_reads = next_layer.input_reads
            gdp = next_layer.self_attn
            if (
                cur_layer.overlap_gather
                and self.num_residual_streams == 3
                and not self.residual_in_fp32
                and config.rms_norm_eps == 1e-5
                and config.wide_residual_max_forget == 0.1
                and not envs.VLLM_BATCH_INVARIANT
                and vllm_config.compilation_config.mode == CompilationMode.VLLM_COMPILE
                and vllm_config.compilation_config.backend == "inductor"
                and isinstance(gdp, MistralGDPAttention)
                and isinstance(gdp.wqkv_gate.quant_method, UnquantizedLinearMethod)
                and gdp.wqkv_gate.weight.shape == (4608, 3072)
            ):
                from .rdna_handoff import MixedReduction

                if mixed is None:
                    mixed = MixedReduction()
                assert cur_layer.mixer_overlap_name is not None
                entry = context[cur_layer.mixer_overlap_name]
                assert isinstance(entry, _MixerOverlap)
                entry.mixed = mixed
                cfg = vllm_config.model_config
                mm = cfg.multimodal_config
                if (
                    cfg.enable_prompt_embeds
                    or cfg.enable_sleep_mode
                    or vllm_config.weight_transfer_config is not None
                    or (
                        mm is not None
                        and (mm.enable_mm_embeds or mm.mm_encoder_tp_mode != "weights")
                    )
                ):
                    entry.local_shared = False
                cur_layer.to_gdp = True
                cur_layer.next_route = next_layer.mixer_overlap_name or ""
                next_layer.projected = True
        if get_pp_group().is_last_rank and self.end_layer > self.start_layer:
            last_layer = cast(
                MistralLarge5DecoderLayer, self.layers[self.end_layer - 1]
            )
            last_layer.next_wide_reads = lambda: (
                WideRead(self.wide_residual_readout, self.norm),
            )

        self.mixed_reduction = mixed
        self.sp_residual = make_sp_residual(vllm_config, self)
        offload = vllm_config.offload_config
        if (
            mixed is not None
            and self.sp_residual is None
            and not vllm_config.model_config.enable_sleep_mode
            and vllm_config.weight_transfer_config is None
            and not offload.uva.cpu_offload_gb
            and not offload.prefetch.offload_group_size
        ):
            s = vllm_config.speculative_config
            if (
                s is not None
                and (
                    (
                        s.method == "mtp"
                        and s.num_speculative_tokens == 2
                        and not s.parallel_drafting
                        and not s.num_speculative_tokens_per_batch_size
                    )
                    or (
                        s.method == "dflash"
                        and s.num_speculative_tokens == 8
                        and s.draft_sample_method == "probabilistic"
                        and s.rejection_sample_method == "standard"
                        and s.num_speculative_tokens_per_batch_size
                        and tuple(map(tuple, s.num_speculative_tokens_per_batch_size))
                        == ((1, 1, 4), (2, 2, 5), (3, 3, 3), (4, 4, 2))
                    )
                )
                and not s.enable_adaptive_verification
                and vllm_config.scheduler_config.max_num_seqs == 4
            ):
                from .rdna_handoff import DecodeReduction

                mixed.output.decode = DecodeReduction()
                if s.method == "dflash":
                    mixed.output.rows = (*mixed.output.rows, 8192)
            for spec, layer in zip(self.layer_specs, self.layers, strict=True):
                if layer.overlap_gather and layer.mixer_overlap_name is not None:
                    entry = context[layer.mixer_overlap_name]
                    assert isinstance(entry, _MixerOverlap)
                    entry.decode = mixed.output.decode
                gdp = layer.self_attn
                if (
                    isinstance(gdp, MistralGDPAttention)
                    and not spec.is_moe
                    and gdp.o_proj.reduce_results
                    and isinstance(gdp.o_proj.quant_method, UnquantizedLinearMethod)
                    and gdp.o_proj.weight.shape == (3072, 384)
                ):
                    gdp.output_plan = mixed.output
                elif (
                    mixed.output.decode is not None
                    and isinstance(gdp, MistralSparseMQAAttention)
                    and isinstance(gdp.attn.impl, SparseMQAImpl)
                ):
                    gdp.attn.impl.decode_plan = mixed.output.decode

        self.make_empty_intermediate_tensors = (
            _make_empty_wide_residual_intermediate_tensors_factory(
                config.hidden_size,
                self.num_residual_streams,
                self.residual_in_fp32,
            )
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                assert input_ids is not None
                hidden_states = self.embed_input_ids(input_ids)
            if self.residual_in_fp32:
                hidden_states = hidden_states.float()
            residual_streams = hidden_states.repeat(1, self.num_residual_streams)
        else:
            assert intermediate_tensors is not None
            residual_streams = intermediate_tensors["hidden_states"]

        num_tokens = positions.shape[-1]
        taps = self.aux_hidden_state_layers
        if taps and (
            self.start_layer != 0
            or self.end_layer != len(self.layer_specs)
            or taps[0] < 0
            or taps[-1] > self.end_layer
        ):
            raise ValueError("ML5 auxiliary capture requires a complete local decoder")
        if self.sp_residual is not None and self.sp_residual.applies(num_tokens):
            if taps:
                raise RuntimeError(
                    "ML5 auxiliary capture requires non-sharded residuals"
                )
            residual_streams = sp_shard(residual_streams)
            with self.sp_residual.active():
                block_input: tuple[WideReadResult, ...] | None = None
                for idx in range(self.start_layer, self.end_layer):
                    layer = self.layers[idx]
                    residual_streams, block_input = layer(
                        positions, residual_streams, block_input, sp_residual=True
                    )
            assert block_input is not None and block_input[0][0] is not None
            gather, _ = sp_residual_ops(num_tokens)
            return gather(block_input[0][0])

        block_input = None
        captured: list[torch.Tensor] = []
        for idx in range(self.start_layer, self.end_layer):
            layer = self.layers[idx]
            if idx in taps:
                # Tap zero is the unmodified embedding. Each later mixer gets
                # its own learned residual mixture before RMS normalization.
                if idx == 0:
                    captured.append(
                        residual_streams[:, : self.config.hidden_size]
                        .to(self.norm.weight.dtype)
                        .contiguous()
                    )
                else:
                    captured.append(
                        layer.attention_wide_residual.read(residual_streams).to(
                            self.norm.weight.dtype
                        )
                    )
            residual_streams, block_input = layer(
                positions, residual_streams, block_input
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": residual_streams})

        if block_input is not None:
            output = block_input[0][0]
            assert output is not None
        else:
            output = self.wide_residual_readout.read_normed(residual_streams, self.norm)
        if taps:
            if self.end_layer in taps:
                # Capture the final residual before normalization.
                captured.append(
                    self.wide_residual_readout.read(residual_streams).to(
                        self.norm.weight.dtype
                    )
                )
            assert len(captured) == len(taps)
            return output, captured
        return output


class MistralLarge5HybridState(HasInnerState, IsHybrid, SupportsMambaPrefixCaching):
    """Linear-attention state layout & hybrid block packing for ML5."""

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MistralGDPAttention.state_dtype(
            cast(torch.dtype, vllm_config.model_config.dtype),
            vllm_config.cache_config,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return MistralGDPAttention.state_shape(
            vllm_config.model_config.hf_text_config,
            vllm_config.parallel_config.tensor_parallel_size,
            vllm_config.num_speculative_tokens,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_packed_hybrid_block_size(
        cls,
        vllm_config: VllmConfig,
        attn_page_size_1_token: int,
        mamba_page_size: int,
        alignment: int,
    ) -> int | None:
        return packed_hybrid_block_size(
            vllm_config, attn_page_size_1_token, mamba_page_size, alignment
        )


def _linear_precision_sets_for_module(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Classify checkpoint-expanded layer paths by target weight precision."""
    mxfp8_linears: set[str] = set()
    bf16_linears: set[str] = set()
    mxfp8_moe_prefixes: set[str] = set()
    mxfp4_moe_prefixes: set[str] = set()
    for name, module in root.named_modules():
        if isinstance(module, LinearBase):
            parent, dot, leaf = name.rpartition(".")
            shards = packed_modules_mapping.get(leaf, [leaf])
            expanded = [f"{parent}{dot}{shard}" for shard in shards]
            if isinstance(module.quant_method, UnquantizedLinearMethod):
                bf16_linears.update(expanded)
            elif hasattr(module, "weight") and module.weight.dtype == MXFP8_VALUE_DTYPE:
                mxfp8_linears.update(expanded)
                if current_platform.is_rocm():
                    from vllm.platforms.rocm import on_gfx1100

                    if on_gfx1100() and module.weight.shape in (
                        (3072, 384),
                        (768, 3072),
                        (3072, 768),
                        (1024, 3072),
                        (3072, 1024),
                        (1536, 3072),
                        (512, 3072),
                    ):
                        module._rocm_skinny_gemm = True
        elif isinstance(module, RoutedExperts) and isinstance(
            getattr(module, "quant_method", None),
            ML5_MXFP4_MOE_METHODS,
        ):
            mxfp4_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                mxfp4_moe_prefixes.add(name.removesuffix("routed_experts"))
        elif (
            hasattr(module, "w13_weight")
            and module.w13_weight.dtype == MXFP8_VALUE_DTYPE
        ):
            mxfp8_moe_prefixes.add(f"{name}.")
            if name.endswith(".routed_experts"):
                mxfp8_moe_prefixes.add(name.removesuffix("routed_experts"))
    return mxfp8_linears, mxfp8_moe_prefixes, mxfp4_moe_prefixes, bf16_linears


def prepare_ml5_weights(
    root: nn.Module,
    packed_modules_mapping: dict[str, list[str]],
    weights: Iterable[tuple[str, torch.Tensor]],
    map_name: Callable[[str], str | None],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Convert BF16 + FP32 `qscale_weight` pairs on the fly with CPU staging."""
    (
        mxfp8_linears,
        mxfp8_moe_prefixes,
        mxfp4_moe_prefixes,
        bf16_linears,
    ) = _linear_precision_sets_for_module(root, packed_modules_mapping)
    mxfp8_moe_prefix_tuple = tuple(mxfp8_moe_prefixes)
    mxfp4_moe_prefix_tuple = tuple(mxfp4_moe_prefixes)

    pending_bf16: dict[str, torch.Tensor] = {}
    pending_scales: dict[str, torch.Tensor] = {}
    already_fp8: set[str] = set()
    already_bf16: set[str] = set()
    pending_bf16_fp8_weights: dict[str, torch.Tensor] = {}
    pending_bf16_scales: dict[str, torch.Tensor] = {}

    for raw_name, tensor in weights:
        mapped_name = map_name(raw_name)
        if mapped_name is None:
            continue

        layer, _, leaf = mapped_name.rpartition(".")
        is_mxfp8_target = layer in mxfp8_linears or (
            bool(mxfp8_moe_prefix_tuple) and layer.startswith(mxfp8_moe_prefix_tuple)
        )

        if is_mxfp8_target:
            if leaf == "qscale_act":
                continue
            if leaf == "qscale_weight":
                if layer in pending_bf16:
                    bf16_w = pending_bf16.pop(layer)
                    qweight, qscale = quantize_weight_to_mxfp8(bf16_w, tensor)
                    yield f"{layer}.weight", qweight
                    yield f"{layer}.weight_scale", qscale
                elif layer in already_fp8:
                    already_fp8.remove(layer)
                    yield f"{layer}.weight_scale", mxfp8_scale_exponents(tensor)
                else:
                    pending_scales[layer] = (
                        mxfp8_scale_exponents(tensor).detach().to("cpu", copy=True)
                    )
                continue
            if leaf == "weight":
                if tensor.dtype == MXFP8_VALUE_DTYPE:
                    yield mapped_name, tensor
                    if layer in pending_scales:
                        yield f"{layer}.weight_scale", pending_scales.pop(layer)
                    else:
                        already_fp8.add(layer)
                else:
                    if layer in pending_scales:
                        scale = pending_scales.pop(layer)
                        qweight, qscale = quantize_weight_to_mxfp8(tensor, scale)
                        yield mapped_name, qweight
                        yield f"{layer}.weight_scale", qscale
                    else:
                        pending_bf16[layer] = tensor.detach().to("cpu", copy=True)
                continue
            yield mapped_name, tensor
            continue

        is_mxfp4_moe_target = bool(mxfp4_moe_prefix_tuple) and layer.startswith(
            mxfp4_moe_prefix_tuple
        )
        if is_mxfp4_moe_target:
            if leaf in ("qscale_act", "qscale_weight"):
                continue
            yield mapped_name, tensor
            continue

        if layer in bf16_linears:
            if leaf == "qscale_act":
                continue
            if leaf in ("qscale_weight", "weight_scale"):
                if layer in already_bf16:
                    continue
                if layer in pending_bf16_fp8_weights:
                    fp8_w = pending_bf16_fp8_weights.pop(layer)
                    yield (
                        f"{layer}.weight",
                        dequantize_fp8_weight_to_bf16(fp8_w, tensor),
                    )
                else:
                    pending_bf16_scales[layer] = tensor.detach().to("cpu", copy=True)
                continue
            if leaf == "weight":
                if tensor.dtype == MXFP8_VALUE_DTYPE:
                    if layer in pending_bf16_scales:
                        scale = pending_bf16_scales.pop(layer)
                        yield (
                            f"{layer}.weight",
                            dequantize_fp8_weight_to_bf16(tensor, scale),
                        )
                    else:
                        pending_bf16_fp8_weights[layer] = tensor.detach().to(
                            "cpu", copy=True
                        )
                    continue
                pending_bf16_scales.pop(layer, None)
                already_bf16.add(layer)
                yield mapped_name, tensor
                continue

        yield mapped_name, tensor

    assert not pending_bf16, (
        f"MXFP8 target layers missing qscale_weight: {sorted(pending_bf16)[:8]}"
    )
    assert not pending_scales, (
        f"MXFP8 qscale_weight missing paired weight: {sorted(pending_scales)[:8]}"
    )
    assert not pending_bf16_fp8_weights, (
        f"Unpaired FP8 weights on BF16 layers: {sorted(pending_bf16_fp8_weights)[:8]}"
    )


class MistralLarge5ForCausalLM(
    nn.Module,
    MistralLarge5HybridState,
    SupportsEagle3,
    SupportsPP,
    MixtureOfExperts,
):
    """vLLM-native text CausalLM for Mistral Large 5."""

    packed_modules_mapping: ClassVar[dict[str, list[str]]] = {
        "qkv_proj": ["wq", "wk", "wv"],
        "wqkv_gate": ["wq", "wk", "wv", "wo_gate"],
        "w_decay_beta": ["w_decay", "w_beta"],
        "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "wk_weights_proj": ["wk", "weights_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.model = MistralLarge5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
            self.logits_processor = LogitsProcessor(
                config.vocab_size,
                soft_cap=getattr(config, "softmax_tanh_gating", None),
            )
        else:
            self.lm_head = PPMissingLayer()

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self._init_moe_metadata()

    def _init_moe_metadata(self) -> None:
        self.expert_weights = []
        self.moe_layers = []
        example_moe: MistralLatentMoE | None = None
        for layer in self.model.layers:
            if isinstance(layer, MistralLarge5DecoderLayer) and isinstance(
                layer.mlp, MistralLatentMoE
            ):
                example_moe = layer.mlp
                self.moe_layers.append(layer.mlp.experts)
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = int(getattr(self.config, "n_group", 1))
        self.num_shared_experts = int(getattr(self.config, "n_shared_experts", 0))
        if example_moe is not None:
            moe_cfg = example_moe.experts.moe_config
            num_experts = int(getattr(self.config, "n_routed_experts", 0))
            redundant = int(
                getattr(
                    example_moe.experts.expert_map_manager,
                    "num_redundant_experts",
                    0,
                )
            )
            self.num_routed_experts = num_experts
            self.num_logical_experts = num_experts
            self.num_physical_experts = moe_cfg.num_experts
            self.num_local_physical_experts = moe_cfg.num_local_experts
            self.num_redundant_experts = redundant
        else:
            self.num_routed_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_redundant_experts = 0

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.expert_weights = []
        for layer_idx, layer in enumerate(self.moe_layers):
            self.expert_weights.append(
                [
                    w.view(torch.uint8) if w.element_size() == 1 else w
                    for w in layer.get_expert_weights()
                ]
            )
            layer.set_eplb_state(
                moe_layer_idx=layer_idx,
                expert_load_view=expert_load_view,
                logical_to_physical_map=logical_to_physical_map,
                logical_replica_count=logical_replica_count,
            )

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.moe_layers:
            layer.moe_config.num_local_experts = num_local_physical_experts
            layer.moe_config.num_experts = num_physical_experts
            layer.expert_map_manager.num_redundant_experts = self.num_redundant_experts
            layer.update_expert_map()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def _packed_weights_mapper(self) -> WeightsMapper:
        stacked: dict[str, tuple[str, int | str]] = {}
        for idx, spec in enumerate(self.model.layer_specs):
            attn = f"model.layers.{idx}.self_attn"
            if spec.is_linear_attention:
                stacked[f"{attn}.wq."] = (f"{attn}.wqkv_gate.", 0)
                stacked[f"{attn}.wk."] = (f"{attn}.wqkv_gate.", 1)
                stacked[f"{attn}.wv."] = (f"{attn}.wqkv_gate.", 2)
                stacked[f"{attn}.wo_gate."] = (f"{attn}.wqkv_gate.", 3)
                stacked[f"{attn}.w_decay."] = (f"{attn}.w_decay_beta.", 0)
                stacked[f"{attn}.w_beta."] = (f"{attn}.w_decay_beta.", 1)
                stacked[f"{attn}.q_conv1d."] = (f"{attn}.conv1d.", 0)
                stacked[f"{attn}.k_conv1d."] = (f"{attn}.conv1d.", 1)
                stacked[f"{attn}.v_conv1d."] = (f"{attn}.conv1d.", 2)
            else:
                stacked[f"{attn}.wq."] = (f"{attn}.qkv_proj.", "q")
                stacked[f"{attn}.wk."] = (f"{attn}.qkv_proj.", "k")
                stacked[f"{attn}.wv."] = (f"{attn}.qkv_proj.", "v")
                stacked[f"{attn}.indexer.wk."] = (
                    f"{attn}.indexer.wk_weights_proj.",
                    0,
                )
                stacked[f"{attn}.indexer.weights_proj."] = (
                    f"{attn}.indexer.wk_weights_proj.",
                    1,
                )
        return WeightsMapper(orig_to_new_stacked=stacked)

    def _prepare_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        sublayer_blocks = blocks_of_sublayers(self.config.hybrid_layer_pattern)
        return prepare_ml5_weights(
            self,
            self.packed_modules_mapping,
            weights,
            lambda raw_name: map_ml5_weight_name(raw_name, sublayer_blocks),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Reloaded weights have not passed the profile-time GEMM checks.
        if self.model.mixed_reduction is not None:
            self.model.mixed_reduction.local = False
            self.model.mixed_reduction.output.invalidate()
        loader = AutoWeightsLoader(self)
        return loader.load_weights(
            self._prepare_weights(weights),
            mapper=self._packed_weights_mapper(),
        )


@MULTIMODAL_REGISTRY.register_processor(
    PixtralMultiModalProcessor,
    info=PixtralProcessingInfo,
    dummy_inputs=PixtralDummyInputsBuilder,
)
class MistralLarge5ForConditionalGeneration(
    PixtralForConditionalGeneration,
    MistralLarge5HybridState,
    MixtureOfExperts,
):
    """Pixtral multimodal wrapper around vLLM-native `MistralLarge5ForCausalLM`."""

    language_model: MistralLarge5ForCausalLM

    _trainer_vision_mapper = WeightsMapper(
        orig_to_new_regex={
            re.compile(r"(^|\.)image_tokens_fake_quantizer(\.|$)"): None
        },
        orig_to_new_substr={
            "vision_language_projection.0.": "vision_language_adapter.w_in.",
            "vision_language_projection.2": "vision_language_adapter.w_out",
        },
        orig_to_new_prefix={"mm_embeddings.": "", "mtp_": None},
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if isinstance(self.vision_language_adapter, VisionLanguageAdapter):
            self.vision_language_adapter.gelu.approximate = (
                "tanh"
                if getattr(
                    self.config.vision_config,
                    "projector_gelu_tanh_approximate",
                    False,
                )
                else "none"
            )
        if isinstance(self.pre_mm_projector_norm, RMSNorm):
            self.pre_mm_projector_norm.variance_epsilon = (
                vllm_config.model_config.hf_text_config.rms_norm_eps
            )
        self._sync_moe_metadata_from_language_model()

    def _sync_moe_metadata_from_language_model(self) -> None:
        lm = self.language_model
        self.expert_weights = lm.expert_weights
        self.moe_layers = lm.moe_layers
        self.num_moe_layers = lm.num_moe_layers
        self.num_expert_groups = lm.num_expert_groups
        self.num_shared_experts = lm.num_shared_experts
        self.num_routed_experts = lm.num_routed_experts
        self.num_logical_experts = lm.num_logical_experts
        self.num_physical_experts = lm.num_physical_experts
        self.num_local_physical_experts = lm.num_local_physical_experts
        self.num_redundant_experts = lm.num_redundant_experts

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        self.language_model.set_eplb_state(
            expert_load_view, logical_to_physical_map, logical_replica_count
        )
        self._sync_moe_metadata_from_language_model()

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        self.language_model.update_physical_experts_metadata(
            num_physical_experts, num_local_physical_experts
        )
        self._sync_moe_metadata_from_language_model()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(self._trainer_vision_mapper.apply(weights))
