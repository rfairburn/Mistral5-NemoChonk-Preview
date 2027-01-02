# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_local_logits_stats_kernel,
    _insert_resampled_kernel,
    _rejection_kernel,
    _resample_kernel,
)

# Reductions are only bitwise identical to `rejection_sample` if these match it.
VOCAB_BLOCK_SIZE = 8192
RESAMPLE_BLOCK_SIZE = 1024


@triton.jit
def _local_max_kernel(
    # [num_logits, num_blocks]
    local_max_ptr,
    local_max_stride,
    # [num_logits, local_vocab_size]
    logits_ptr,
    logits_stride,
    BLOCK_SIZE: tl.constexpr,
):
    logit_idx = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    logits = tl.load(logits_ptr + logit_idx * logits_stride + block)
    # tl.maximum ignores NaNs, as in apply_min_p.
    local_max = tl.max(tl.maximum(logits, float("-inf")), axis=0)
    tl.store(local_max_ptr + logit_idx * local_max_stride + block_idx, local_max)


@triton.jit
def _local_min_p_kernel(
    # [num_logits, local_vocab_size]
    logits_ptr,
    logits_stride,
    # [num_logits, local_vocab_size / TARGET_BLOCK_SIZE]
    draft_token_logits_ptr,
    draft_token_logits_stride,
    # [num_logits, NUM_GLOBAL_BLOCKS]
    global_max_ptr,
    global_max_stride,
    # [num_logits]
    draft_sampled_ptr,
    # [num_logits]
    expanded_idx_mapping_ptr,
    # [max_num_reqs]
    min_p_ptr,
    num_logits,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_OFFSET: tl.constexpr,
    NUM_GLOBAL_BLOCKS: tl.constexpr,
    TARGET_BLOCK_SIZE: tl.constexpr,
):
    """Apply the global min_p threshold in place, and extract the logits of the
    draft tokens in this shard."""
    logit_idx = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    logits = tl.load(logits_ptr + logit_idx * logits_stride + block)

    req_state_idx = tl.load(expanded_idx_mapping_ptr + logit_idx)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p != 0.0:
        maxes = tl.load(
            global_max_ptr
            + logit_idx * global_max_stride
            + tl.arange(0, NUM_GLOBAL_BLOCKS)
        )
        threshold = tl.max(maxes, axis=0) + tl.log(min_p)
        logits = tl.where(logits < threshold, float("-inf"), logits)
        tl.store(logits_ptr + logit_idx * logits_stride + block, logits)

    # Bonus logits have no draft token. The value stored for them is unused.
    draft_token = tl.load(
        draft_sampled_ptr + logit_idx + 1, mask=logit_idx + 1 < num_logits, other=-1
    )
    tl.store(
        draft_token_logits_ptr
        + logit_idx * draft_token_logits_stride
        + block // TARGET_BLOCK_SIZE,
        logits,
        mask=block + BLOCK_OFFSET * BLOCK_SIZE == draft_token,
    )


def _all_gather_blocks(
    comm: PyNcclCommunicator, local_blocks: torch.Tensor, num_shards: int
) -> torch.Tensor:
    """Concatenate the shards' [..., num_blocks] tensors along the last dim."""
    gathered = local_blocks.new_empty(num_shards, *local_blocks.shape)
    comm.all_gather(gathered, local_blocks, stream=torch.cuda.current_stream())
    return gathered.movedim(0, -2).flatten(-2)


def vocab_sharded_rejection_sample(
    comm: PyNcclCommunicator,
    rank: int,
    # [num_logits, local_vocab_size]
    local_logits: torch.Tensor,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits: torch.Tensor,
    # [num_logits]
    draft_sampled: torch.Tensor,
    # [num_reqs + 1]
    cu_num_logits: torch.Tensor,
    # [num_logits]
    pos: torch.Tensor,
    # [num_reqs]
    idx_mapping: torch.Tensor,
    # [num_logits]
    expanded_idx_mapping: torch.Tensor,
    # [num_logits]
    expanded_local_pos: torch.Tensor,
    # [max_num_reqs]
    temperature: torch.Tensor,
    # [max_num_reqs]
    seed: torch.Tensor,
    # [max_num_reqs]
    min_p: torch.Tensor,
    skip_masked_vocab_blocks: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply min_p and `rejection_sample` to vocab-sharded target logits.

    Bitwise equivalent to gathering the target logits first, but only exchanges
    per-block reductions. Requires positive temperatures, temperature-scaled fp32
    target logits, and pre-temperature draft logits sampled at the same temperature.

    Returns:
        The local logits, with min_p applied in place, and the outputs of
        `rejection_sample`.

    """
    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, local_vocab_size = local_logits.shape
    num_speculative_steps, vocab_size = draft_logits.shape[1:]
    num_shards = vocab_size // local_vocab_size
    assert local_logits.dtype == torch.float32 and local_logits.stride(-1) == 1
    assert draft_logits.stride(-1) == 1
    assert num_shards == comm.world_size == 4 and rank == comm.rank
    assert local_vocab_size == 65536 and vocab_size == 262144
    # Every request verifies the same number of its cached draft steps.
    num_draft_tokens = num_logits // num_reqs - 1
    assert num_logits == num_reqs * (num_draft_tokens + 1)
    assert 0 < num_draft_tokens <= num_speculative_steps

    # The block sizes of min_p and resampling are the same.
    local_num_blocks = local_vocab_size // RESAMPLE_BLOCK_SIZE
    num_blocks = num_shards * local_num_blocks
    block_offset = rank * local_num_blocks
    local_max = local_logits.new_empty(num_logits, local_num_blocks)
    _local_max_kernel[(num_logits, local_num_blocks)](
        local_max,
        local_max.stride(0),
        local_logits,
        local_logits.stride(0),
        BLOCK_SIZE=RESAMPLE_BLOCK_SIZE,
    )
    global_max = _all_gather_blocks(comm, local_max, num_shards)

    # Target max and sumexp, draft max and sumexp, and draft token target logits.
    local_num_vocab_blocks = local_vocab_size // VOCAB_BLOCK_SIZE
    vocab_num_blocks = num_shards * local_num_vocab_blocks
    local_stats = local_logits.new_zeros(5, num_logits, local_num_vocab_blocks)
    _local_min_p_kernel[(num_logits, local_num_blocks)](
        local_logits,
        local_logits.stride(0),
        local_stats[4],
        local_stats.stride(1),
        global_max,
        global_max.stride(0),
        draft_sampled,
        expanded_idx_mapping,
        min_p,
        num_logits,
        BLOCK_SIZE=RESAMPLE_BLOCK_SIZE,
        BLOCK_OFFSET=block_offset,
        NUM_GLOBAL_BLOCKS=num_blocks,
        TARGET_BLOCK_SIZE=VOCAB_BLOCK_SIZE,
    )
    # Only accessed for greedy requests.
    target_local_argmax = local_logits.new_empty(
        num_logits, vocab_num_blocks, dtype=torch.int64
    )
    local_draft_logits = draft_logits.narrow(
        -1, rank * local_vocab_size, local_vocab_size
    )
    _compute_local_logits_stats_kernel[(num_logits, local_num_vocab_blocks)](
        target_local_argmax,
        target_local_argmax.stride(0),
        local_stats[0],
        local_stats.stride(1),
        local_stats[1],
        local_stats.stride(1),
        local_stats[2],
        local_stats.stride(1),
        local_stats[3],
        local_stats.stride(1),
        local_logits,
        local_logits.stride(0),
        local_draft_logits,
        local_draft_logits.stride(0),
        local_draft_logits.stride(1),
        local_vocab_size,
        None,  # draft_logits_row_mapping_ptr
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        local_vocab_size,
        num_logits,
        BLOCK_SIZE=VOCAB_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=True,
        draft_temp_ptr=temperature,
    )
    stats = _all_gather_blocks(comm, local_stats, num_shards)

    sampled = draft_sampled.new_empty(
        num_reqs, num_speculative_steps + 1, dtype=torch.int64
    )
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    target_rejected_logsumexp = local_logits.new_empty(num_reqs)
    draft_rejected_logsumexp = local_logits.new_empty(num_reqs)
    _rejection_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        target_rejected_logsumexp,
        draft_rejected_logsumexp,
        stats[4],
        stats.stride(1),
        target_local_argmax,
        target_local_argmax.stride(0),
        stats[0],
        stats.stride(1),
        stats[1],
        stats.stride(1),
        draft_sampled,
        draft_logits,
        draft_logits.stride(0),
        draft_logits.stride(1),
        vocab_size,
        None,  # draft_logits_row_mapping_ptr
        stats[2],
        stats.stride(1),
        stats[3],
        stats.stride(1),
        cu_num_logits,
        idx_mapping,
        temperature,
        seed,
        pos,
        None,  # synthetic_conditional_rates_ptr
        None,  # cumulative_log_p_ptr
        None,  # local_residual_mass_ptr
        0,  # local_residual_mass_stride
        None,  # fly_entropy_ptr
        0.0,  # fly_entropy_threshold
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS=triton.next_power_of_2(vocab_num_blocks),
        HAS_DRAFT_LOGITS=True,
        SYNTHETIC_MODE=False,
        USE_BLOCK_VERIFICATION=False,
        FLY_WINDOW_SIZE=0,
        num_warps=1,
        draft_temp_ptr=temperature,
        TARGET_BLOCK_SIZE=VOCAB_BLOCK_SIZE,
    )

    # Token ids, and bitcast fp32 Gumbel values, so that one exchange suffices.
    local_resampled = local_logits.new_empty(
        2, num_reqs, local_num_blocks, dtype=torch.int32
    )
    _resample_kernel[(num_reqs, local_num_blocks)](
        local_resampled[0],
        local_resampled.stride(1),
        local_resampled[1].view(torch.float32),
        local_resampled.stride(1),
        local_logits,
        local_logits.stride(0),
        target_rejected_logsumexp,
        draft_logits,
        draft_logits.stride(0),
        draft_logits.stride(1),
        vocab_size,
        None,  # draft_logits_row_mapping_ptr
        draft_rejected_logsumexp,
        num_sampled,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        seed,
        pos,
        None,  # cumulative_log_p_ptr
        None,  # contexts_ptr
        0,  # contexts_stride
        None,  # watermarking_ptr
        None,  # watermarking_skip_mask_ptr
        0,  # watermark_key_0
        0,  # watermark_key_1
        vocab_size,
        BLOCK_SIZE=RESAMPLE_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=True,
        USE_FP64=False,
        USE_BLOCK_VERIFICATION=False,
        CONTEXT_WIDTH=1,
        WATERMARK=False,
        DEDUPLICATE_CONTEXTS=False,
        SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,
        draft_temp_ptr=temperature,
        BLOCK_OFFSET=block_offset,
    )
    resampled = _all_gather_blocks(comm, local_resampled, num_shards)

    _insert_resampled_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        resampled[0],
        resampled.stride(1),
        resampled[1].view(torch.float32),
        resampled.stride(1),
        num_blocks,
        cu_num_logits,
        expanded_idx_mapping,
        temperature,
        PADDED_RESAMPLE_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
        # See rejection_sample: the kernel updates num_sampled in place.
        num_warps=1,
    )
    return local_logits, sampled, num_sampled
