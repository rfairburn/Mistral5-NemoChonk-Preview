# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host metadata determines the collective sequence for every TP rank."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.vocab_verifier import _WIDTHS, VocabVerifier
from vllm.v1.worker.gpu.states import RequestState

VOCAB = 262144
MAX_REQS = 4
DEVICE = torch.device(current_platform.device_type)


@pytest.fixture
def make_verifier(default_vllm_config):
    def make(method):
        widths = _WIDTHS[method]
        states = RequestState(MAX_REQS, 64, 40, widths[-1], VOCAB, DEVICE)
        sampler = Sampler(default_vllm_config, MAX_REQS, VOCAB, DEVICE, states)
        for i in range(MAX_REQS):
            sampler.add_request(i, SamplingParams(seed=i))
        return VocabVerifier(None, None, None, sampler, None, widths)

    return make


def _batch(widths, **overrides):
    n = len(widths)
    offsets = np.cumsum([0, *(w + 1 for w in widths)], dtype=np.int32)
    total = int(offsets[-1])
    buffers = InputBuffers(max(n, 1), max(total, 1), DEVICE)
    batch = InputBatch.make_dummy(max(n, 1), max(total, 1), buffers)
    return replace(
        batch,
        num_reqs=n,
        num_draft_tokens=sum(widths),
        logits_indices=torch.arange(total, device=DEVICE),
        cu_num_logits_np=offsets,
        **overrides,
    )


@pytest.mark.parametrize("method,accepted", [("mtp", {2}), ("dflash", {2, 3, 4, 5, 8})])
def test_uniform_widths(make_verifier, method, accepted):
    """DFlash may verify fewer tokens than its trained width of 8; MTP may not
    borrow those widths."""
    verifier = make_verifier(method)
    for num_reqs in range(1, MAX_REQS + 1):
        for width in range(10):
            supported = verifier.supports(_batch([width] * num_reqs), None)
            assert supported == (width in accepted), (num_reqs, width)


@pytest.mark.parametrize(
    "widths",
    [
        [],
        [2] * (MAX_REQS + 1),
        # The mean width is not an integer.
        [2, 3],
        # The mean width is accepted, so only the offsets reveal the raggedness.
        [3, 5],
        [5, 3],
        [8, 4, 2, 2],
    ],
)
def test_unsupported_batch_shapes_fall_back(make_verifier, widths):
    assert not make_verifier("dflash").supports(_batch(widths), None)


@pytest.mark.parametrize(
    "overrides", [{"has_prefill": True}, {"decode_graph_eligible": False}]
)
def test_non_decode_batches_fall_back(make_verifier, overrides):
    assert not make_verifier("dflash").supports(_batch([4, 4], **overrides), None)


@pytest.mark.parametrize(
    "method,width,stride", [("mtp", 2, 3), ("dflash", 4, 9), ("dflash", 8, 9)]
)
def test_grammar_masks_cover_the_proposal_width(make_verifier, method, width, stride):
    """Masks hold a row per proposed token and the bonus, however few are verified."""
    verifier = make_verifier(method)
    batch = _batch([width] * 3)

    def supports(rows_per_req, words=VOCAB // 32, dtype=np.int32):
        mask = np.zeros((2 * rows_per_req, words), dtype=dtype)
        return verifier.supports(batch, GrammarOutput(["a", "b"], mask))

    for rows_per_req in (3, 5, 9):
        assert supports(rows_per_req) == (rows_per_req == stride), rows_per_req
    assert not supports(stride, words=VOCAB // 32 // 4)
    assert not supports(stride, dtype=np.int64)
