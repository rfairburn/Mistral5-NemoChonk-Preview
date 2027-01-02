# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vocabulary-parallel verification for the gfx1100 ML5 FP32 target head."""

from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    gather_draft_sampled,
)
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)
_VOCAB = 262144
_SHARD = _VOCAB // 4
# Draft tokens verified per request, by method. The largest is the proposal width.
_WIDTHS = {"mtp": (2,), "dflash": (2, 3, 4, 5, 8)}


class VocabVerifier:
    def __init__(
        self,
        comm: "PyNcclCommunicator",
        processor: "LogitsProcessor",
        head: "ParallelLMHead",
        sampler: Sampler,
        draft: DraftLogitsCache,
        widths: tuple[int, ...],
    ) -> None:
        self.comm = comm
        self.processor = processor
        self.head = head
        self.sampler = sampler
        self.draft = draft
        self.widths = widths
        # Bitmasks cover the proposal width, even if fewer tokens are verified.
        self.grammar = StructuredOutputsWorker(_SHARD, mask_stride=widths[-1] + 1)

    @classmethod
    def create(
        cls, runner: "GPUModelRunner", draft: DraftLogitsCache | None
    ) -> "VocabVerifier | None":
        spec = runner.speculative_config
        parallel = runner.parallel_config
        if (
            spec is None
            or not current_platform.is_rocm()
            or getattr(runner.model_config.hf_text_config, "model_type", None)
            != "mistral_large5"
            or runner.vocab_size != _VOCAB
            or runner.max_num_reqs != 4
            or runner.lora_config is not None
            or runner.masked_token_ids is not None
            or parallel.tensor_parallel_size != 4
            or parallel.decode_context_parallel_size != 4
            or parallel.prefill_context_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.enable_batch_sharded_sampling
            or spec.method not in _WIDTHS
            or spec.num_speculative_tokens != _WIDTHS[spec.method][-1]
            or runner.decode_query_len != spec.num_speculative_tokens + 1
            or spec.draft_sample_method != "probabilistic"
            or spec.rejection_sample_method != "standard"
            or spec.enable_adaptive_verification
        ):
            return None

        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
        from vllm.models.mistral.mistral_large5.nvidia.model import (
            MistralLarge5ForConditionalGeneration,
        )

        if type(runner.model) is not MistralLarge5ForConditionalGeneration:
            return None
        if spec.method == "dflash":
            from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
                DFlash2Speculator,
            )

            if type(runner.speculator) is not DFlash2Speculator:
                return None
        widths = _WIDTHS[spec.method]
        lm = runner.model.language_model
        head = lm.lm_head
        processor = lm.logits_processor
        sampler = runner.sampler
        tp = get_tp_group()
        comm = getattr(tp.device_communicator, "pynccl_comm", None)
        # Agree once at startup: a rank-local fallback would split the collectives.
        eligible = (
            comm is not None
            and not comm.disabled
            and comm.rank == tp.rank_in_group
            and comm.world_size == 4
            and processor._use_ml5_head
            and processor.use_all_gather
            and processor.soft_cap is None
            and processor.scale == 1.0
            and processor.org_vocab_size == _VOCAB
            and isinstance(head, ParallelLMHead)
            and head.tp_size == 4
            and head.shard_indices.org_vocab_start_index == comm.rank * _SHARD
            and hasattr(head, "weight")
            and head.weight.shape == (_SHARD, 3072)
            and head.weight.dtype == torch.bfloat16
            and head.weight.stride() == (3136, 1)
            and draft is not None
            and draft.row_mapping is None
            and draft.values.shape[1:] == (widths[-1], _VOCAB)
            and draft.values.stride(-1) == 1
            and draft.values.dtype == torch.float32
            and type(runner.rejection_sampler) is RejectionSampler
            and type(sampler) is Sampler
            and not sampler.compute_nans
            and not sampler.return_sampling_mask
            and not sampler.use_fp64_gumbel
            and sampler.trace_replay_state is None
            and sampler.sampling_states.draft_temperature
            is sampler.sampling_states.temperature
            and list(map(type, sampler.logits_processors))
            == [LogitBiasState, PenaltiesState, BadWordsState]
        )
        votes = torch.tensor(int(eligible), device="cpu")
        torch.distributed.all_reduce(votes, group=tp.cpu_group)
        if votes.item() != 4:
            return None
        assert comm is not None and sampler is not None and draft is not None
        logger.info(
            "Enabled ML5 vocabulary-sharded verification for %s decode of %s tokens.",
            spec.method,
            widths,
        )
        return cls(comm, processor, head, sampler, draft, widths)

    def supports(self, batch: InputBatch, grammar: GrammarOutput | None) -> bool:
        # Only replicated host metadata may select the collective sequence.
        n = batch.num_reqs
        if n not in (1, 2, 3, 4):
            return False
        width = batch.num_draft_tokens // n
        if (
            width not in self.widths
            or batch.has_prefill
            or not batch.decode_graph_eligible
            or batch.num_draft_tokens != width * n
            or batch.logits_indices.numel() != (width + 1) * n
            or not np.array_equal(
                batch.cu_num_logits_np, np.arange(n + 1) * (width + 1)
            )
        ):
            return False
        if grammar is not None:
            mask = grammar.grammar_bitmask
            if mask.dtype != np.int32 or mask.shape != (
                len(grammar.structured_output_request_ids) * self.grammar.mask_stride,
                _VOCAB // 32,
            ):
                return False

        idx = batch.idx_mapping_np
        sampler = self.sampler
        states = sampler.sampling_states
        bias, penalties, words = sampler.logits_processors
        assert isinstance(bias, LogitBiasState)
        assert isinstance(penalties, PenaltiesState)
        assert isinstance(words, BadWordsState)
        budget = sampler.thinking_budget_state
        return not (
            sampler.get_logprobs_dims(idx) is not None
            or not np.all(states.temperature.np[idx] > 0)
            or np.any(states.top_k.np[idx] != _VOCAB)
            or np.any(states.top_p.np[idx] != 1)
            or np.any(bias.use_logit_bias[idx])
            or np.any(penalties.use_penalty[idx])
            or np.any(words.num_bad_words.np[idx])
            or (budget.enabled and np.any(budget.use_thinking_budget[idx]))
        )

    def __call__(
        self,
        hidden_states: torch.Tensor,
        batch: InputBatch,
        grammar: GrammarOutput | None,
    ) -> SamplerOutput:
        from vllm.v1.worker.gpu.spec_decode.vocab_shard import (
            vocab_sharded_rejection_sample,
        )

        logits = self.processor(self.head, hidden_states, skip_gather=True)
        if grammar is not None:
            start = self.comm.rank * (_SHARD // 32)
            mask = grammar.grammar_bitmask[:, start : start + _SHARD // 32]
            self.grammar.apply_grammar_bitmask(
                logits,
                batch,
                grammar.structured_output_request_ids,
                np.ascontiguousarray(mask),
            )
        prefill_len = self.sampler.req_states.prefill_len.gpu
        drawn, pos = gather_draft_sampled(
            batch.input_ids,
            batch.positions,
            batch.logits_indices,
            batch.expanded_idx_mapping,
            batch.expanded_local_pos,
            prefill_len,
        )
        states = self.sampler.sampling_states
        states.apply_temperature(
            logits, batch.expanded_idx_mapping, batch.idx_mapping_np
        )
        _, sampled, counts = vocab_sharded_rejection_sample(
            self.comm,
            self.comm.rank,
            logits,
            self.draft.values,
            drawn,
            batch.cu_num_logits,
            pos,
            batch.idx_mapping,
            batch.expanded_idx_mapping,
            batch.expanded_local_pos,
            states.temperature.gpu,
            states.seeds.gpu,
            states.min_p.gpu,
            bool(np.any(self.sampler.may_mask_logits[batch.idx_mapping_np])),
        )
        counts, rejected = get_num_sampled_and_rejected(
            counts, batch.seq_lens, batch.cu_num_logits, batch.idx_mapping, prefill_len
        )
        return SamplerOutput(sampled, None, None, counts, rejected)
