# NemoChonk Nano on four RX 7900 XTX GPUs

This fork targets low latency for one interactive user without giving up
long-prompt throughput or four concurrent 262,144-token sequences. The reference
is [R25 (Skein)](https://github.com/rfairburn/Mistral5-NemoChonk-Preview/commit/970a8a1d2926c50b4c4f2c94b96f070d5b5bcaf5),
not a stock vLLM release. It uses the original Nano checkpoint, including its
MXFP4 routed experts and built-in multi-token predictor (MTP). No converted
weights or separate draft model are needed. This is not a Flash configuration.

## Reproduce the environment

The reference machine ran Linux x86-64 with four 24 GiB `gfx1100` cards, each
negotiating PCIe 4.0 x16 under load. Check the upstream links as well as the
cards. Rank order and peer bandwidth matter on PCIe. Start with idle cards and
monitor memory and junction temperatures, especially for long prefills.

The measured server used a ROCm wheel built from `6a8840df20a9417bd0591cbf0ad2cbbef284ea4d`
with the R25 Python package overlaid. R25 changes no native sources relative to
that base. The following is a portable reconstruction: build the wheel directly
from R25 instead of maintaining an overlay. It pins the main dependencies, not
every transitive package. The reference used `uv` 0.13.17, the ROCm 10.0 HIP
compiler and RCCL 2.30.4. Install the matching driver and development tools first.

```bash
set -euo pipefail
git clone https://github.com/rfairburn/Mistral5-NemoChonk-Preview.git nemo-r25
cd nemo-r25
git checkout --detach 970a8a1d2926c50b4c4f2c94b96f070d5b5bcaf5
export ROCM_PATH=${ROCM_PATH:-/opt/rocm/core-10.0}
export ROCM_HOME="$ROCM_PATH" HIP_PATH="$ROCM_PATH" PATH="$ROCM_PATH/bin:$PATH"
export PYTORCH_ROCM_ARCH=gfx1100 VLLM_TARGET_DEVICE=rocm CMAKE_BUILD_TYPE=Release
uv venv --python 3.12.16 .venv
source .venv/bin/activate
amd=https://stable.repo.amd.com/rocm/whl-next/
pins="$VIRTUAL_ENV/rocm-pins.txt"
printf '%s\n' 'torch==2.13.0+rocm10.0.0' 'torchvision==0.28.0+rocm10.0.0' \
  'triton==3.8.0+git4cff872c.rocm10.0.0' 'rocm==10.0.0' \
  'transformers==5.27.1' 'mistral_common==2.0.0rc1' > "$pins"
uv pip install --index "$amd" -c "$pins" torch
uv pip install --index "$amd" -c "$pins" 'torch[device-gfx1100]' 'rocm[libraries,device-gfx1100]'
uv pip install --index "$amd" -c "$pins" 'torchvision[device-gfx1100]'
uv pip install -c "$pins" --override "$pins" -r requirements/rocm.txt \
  'cmake>=3.26.1' ninja wheel jinja2
MAX_JOBS=12 nice -n 19 uv build --wheel --no-build-isolation --python "$VIRTUAL_ENV/bin/python"
uv pip install -c "$pins" --override "$pins" dist/vllm-*.whl
sp=$("$VIRTUAL_ENV/bin/python" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
test -d "$sp/_rocm_sdk_core/share/amd_smi"
printf '%s\n' "$sp/_rocm_sdk_core/share/amd_smi" > "$sp/amd_smi.pth"
uv pip check
cd ..  # Do not import the unbuilt checkout instead of the installed wheel.
"$VIRTUAL_ENV/bin/python" -I -c 'import amdsmi, vllm._C, vllm._rocm_C, torch; print(torch.__version__, torch.version.hip)'
```

The build may warn that it expects PyTorch 2.14 or newer. The tested stack
used the AMD 2.13 device wheels above, not PyPI's default torch. CPython 3.12.16
is the historical server version, not a recommendation for benchmark clients.
Use a separate modern client environment when comparing builds.

## Launch locally

In the same shell, download the [Nano snapshot](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/734979ee6f2e51b194a223139ce58b00f7a6dde2)
with the Hugging Face CLI, or set `MODEL` to that complete local snapshot.
Run the server directly; a model manager is not required. `0,1,3,2` is the
tested device order, not a universal optimum. Adjust both masks together.

```bash
MODEL=$(hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 734979ee6f2e51b194a223139ce58b00f7a6dde2)
export HIP_VISIBLE_DEVICES=0,1,3,2 CUDA_VISIBLE_DEVICES=0,1,3,2
unset NCCL_PROTO NCCL_ALGO
export NCCL_TUNER_PLUGIN=none
export HSA_TOOLS_DISABLE_REGISTER=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256 VLLM_ROCM_USE_RDNA_FUSED_MQA_PREFILL=1
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
cache="${XDG_CACHE_HOME:-$HOME/.cache}/nemo-r25-gfx1100"
export VLLM_CACHE_ROOT="$cache/vllm" TRITON_CACHE_DIR="$cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
vllm serve "$MODEL" \
  --host 127.0.0.1 --port 8000 \
  --served-model-name Mistral-5-Nano-NemoChonk-95B-A7B-MXFP4 \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --tensor-parallel-size 4 --decode-context-parallel-size 4 \
  --max-model-len 262144 --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --kv-cache-memory-bytes 1811939328 --kv-offloading-size 48 \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --enable-per-request-metrics --enable-prompt-tokens-details \
  --enable-force-include-usage --max-logprobs 0 \
  --compilation-config.mode 3 --compilation-config.cudagraph_mode FULL_DECODE_ONLY \
  --compilation-config.cudagraph_capture_sizes '[1,2,4,8,12,16]' \
  --speculative-config.method mtp --speculative-config.num_speculative_tokens 2 \
  --speculative-config.draft_sample_method probabilistic
```

- Tensor parallelism splits the model over four GPUs. Decode context parallelism
  shards the attention cache across **those same four GPUs**, not another four.
  The 8,192-token scheduler budget chunks long prefills; it is not the context limit.
- The KV budget is **per GPU**. Check the startup log for usable capacity:
  1,089,750 tokens here, versus 1,048,576 needed for four full sequences.
  Each sequence's limit includes the response. `--max-num-seqs` alone does not
  guarantee capacity. Verify no preemption under load.
- `--kv-offloading-size 48` adds a 48 GiB prefix cache in system RAM, in total
  rather than per GPU. It holds about 8.5 million tokens, so more than four
  conversations can take turns on the four slots without rereading a prompt that
  was evicted from VRAM. It does not add slots or extend the context limit: a
  running sequence must still fit in VRAM. vLLM copies prompts to RAM as it
  processes them, not only when VRAM is full. By default
  (`offload_prompt_only`), generated tokens are not copied until a later prompt
  includes them, so if a conversation is evicted from VRAM before its next turn,
  usually only its latest response must be reread. The memory is allocated and
  pinned at startup, so use a smaller size or omit the flag if the host cannot
  spare it. The cache is empty again after a restart. See the [KV offloading
  guide](docs/features/kv_offloading_usage.md).
- `HSA_TOOLS_DISABLE_REGISTER=1` stops two ROCm runtime threads in each GPU
  worker process from busy-waiting. CPU use per worker fell from about 200% (two
  full CPU threads) to 2% when idle, and from about 360% to 190% during
  inference, with no clear change in speed. Use it for normal operation; unset
  it when using ROCm profiling tools, which may need that registration.
- Two draft tokens give three target verification rows per user. Several
  kernels specialize for 3 or 12 rows; these are not the CLI capture list.
  Use separate compiler caches per build and exclude initial compilation and
  graph capture from warm timings.
- Let RCCL choose its protocol and algorithm. Forcing low-latency mode changed
  BF16 reduction results in testing and made some large transfers slower.

From another shell, check `curl -fsS http://127.0.0.1:8000/health` and
`curl -fsS http://127.0.0.1:8000/v1/models`, then use the
[example requests](README.md#query-the-server) with the served name above.

## What changed and why

Use `git show <commit>` to inspect each change. Start with the
[stream scheduling](vllm/models/mistral/mistral_large5/nvidia/model.py),
[calibrated reductions](vllm/models/mistral/mistral_large5/nvidia/rdna_handoff.py)
and [MXFP4 kernels](vllm/model_executor/layers/fused_moe/experts/mxfp4_fused_triton_moe.py).
These paths target particular shapes and hardware; the fallback often matters
as much as the fast path.

| Commits | Change | Reason |
| --- | --- | --- |
| `8fa5cbf`, `a5f3da0` | RDNA recurrence, sparse attention and MXFP4 paths | Adapt the ROCm base to wave32 execution and reuse work across verification rows. |
| `68f373e`, `cb15bd6`, `623f221`, `5e601ac` | Shard index selection by row, compact candidate exchange and specialize FP8 scoring | Send less data over PCIe at long context, including uneven batches. |
| `846ccb2`, `dfae870`, `e8b102f`, `7803ad3` | Small router and vocabulary projections, sparse routed expert decode and packed-stride fix | Avoid generic large-batch work and keep distinct expert reductions from aliasing. |
| `d12ea3a`, `db72a49` | Long-context and mixed prefill/decode paths | Process long prompts efficiently while other requests are decoding. |
| `5af66ba`, `5c2654f`, `325b4fd`, `196beff`, `8ad029b` | Overlap routed experts, mixer work, prefill reductions and attention merges | Hide communication behind independent computation rather than changing the math. |
| `dae7496`, `32be90c` (R21) | Gather owner-local shared outputs and narrow GDP inputs | Exchange smaller intermediate tensors instead of redundant full-width results. |
| `0210651` (R22) | Unpack MXFP4 pairs together for prefill | Reduce conversion work without changing checkpoint storage or decode. |
| `cd9ac46` (R23) | Gather eligible three-row partials, then sum locally in calibrated RCCL order | Reduce small-collective latency; retain the original reduction if calibration fails. |
| `1ea52a2` (R24) | Change sparse FP8 decode workgroup geometry | Reduce register spills without changing split boundaries or merge order. |
| `970a8a1` (R25) | Fuse expert activation with pair compaction, move router conversion into the kernel and remove redundant output copies | Shorten decode rounds without changing MTP, mixed-batch GDP handling or weights. |

## Measure the same workload

The final comparison used warm servers in R24, R25, R25, R24 order. Warm up
both solo and concurrent shapes. Use distinct uncached prompts, streaming,
1,024 generated tokens per request, `ignore_eos=true`, temperature 1.0,
`top_p=1.0`, `min_p=0.005` and matched seeds. Per build: 12 solo requests at
about 16,500 input tokens, four at 65,670 and four groups of four simultaneous
requests at about 9,950 tokens **each**. Prompt content affects acceptance;
these are reference measurements, not expected results for every workload.

| Workload | R24 prompt tok/s | R25 prompt tok/s | R24 generation tok/s | R25 generation tok/s |
| --- | ---: | ---: | ---: | ---: |
| Solo 16K | 9,105.50 | 9,122.00 | 144.10 | 147.72 |
| Solo 65K | 11,346.97 | 10,971.32 | 141.12 | 146.07 |
| Solo, equal weighting by length | 10,812.55 | 10,542.20 | 142.59 | 146.89 |
| Four active, aggregate | 8,723.42 | 8,724.05 | 406.94 | 403.76 |

- Prompt rate is total input tokens divided by time to first token (last
  first token for a group). Solo generation counts 1,023 tokens after the
  first. Pool token counts and durations separately, not the rates.
- For four streams, sample `/metrics` every 250 ms. Keep the interval after
  all prompts are processed with four running and none waiting. Drop the first
  and last samples, then divide the change in `vllm:generation_tokens_total`
  by elapsed time. Including the drain after one stream finishes gives a
  different number. Track preemptions, cached tokens and slow intervals.
- Solo rounds fell from 13.658 to 13.380 ms; tokens per round rose from 1.9475
  to 1.9654. Report both: acceptance can hide a kernel slowdown or make a
  scheduling change look faster. No decode interval was flagged in this set
  (fewer than four drafts per active stream between retained samples).
- One slow 65K prefill is included. Separate prefill repeats (28 per length
  per build) measured -0.03% at 16K and +0.04% at 65K. Four-stream prefill
  repeats (14 groups per build) measured -1.27%; a small loss remains possible.

### System RAM cache

The comparison above ran without `--kv-offloading-size`. These R25 runs isolate
the 48 GiB cache with the same prompts and server settings. In the rotation
test, eight conversations of about 150,000 tokens each shared four slots, more
than VRAM can hold, and each was then revisited twice with a short follow-up.

| Workload | No RAM cache | 48 GiB RAM cache |
| --- | ---: | ---: |
| Revisit all eight conversations, per round | 81 s | 5.3 s |
| Prompt tokens reused when revisiting | 25.0% | 99.8% |
| New 42K prompt, prompt tok/s | 10,646 | 10,440 |
| Four new 6.6K prompts, aggregate prompt tok/s | 7,438 | 7,092 |
| Solo generation tok/s | 126.6 | 126.3 |
| Four active, aggregate generation tok/s | 325.5 | 323.3 |

Copying new prompts to RAM cost 2% to 5% of prefill speed; generation was within
1%. All 24 replies in each rotation run recalled a code unique to that
conversation, including after a reload from RAM. Follow-ups after long responses
will reuse slightly less, because the latest response may not be in RAM yet.
This was one rotation run and two speed repeats per configuration, using greedy
sampling and different prompts from the table above, so do not compare speeds
between the tables.

## Correctness checks and limits

In sampled R24/R25 comparisons, 232,818,063,360 values matched with no observed
differences. The unchanged mixed GDP path was not part of that count. Scoring
matched on 24,570 positions; tool, vision and prefix-reuse checks passed.
Fresh lookup checks scored 601/720 versus 607/720. This is not proof of
equivalence.

### Regression tests

On R25, 208 of 227 tests passed in the MXFP4 MoE, gate dispatch and Mistral
model test files, not counting the platform skips below. This replaces an
earlier count of 159 passes and 68 failures or errors, most of which came from
an incomplete test setup. No remaining case is a failure in the Mistral 5 Nano
path on gfx1100:

| Tests | Why they do not pass |
| ---: | --- |
| 7 | The emulated MXFP4 path undersizes a buffer for gated activations such as SiLU. This predates the RDNA3 work (`6a8840d`). Nano's activation is not gated, so its buffers are large enough. Six of these tests also expect a separate weight-unpacking step that this path does not use. |
| 4 | They patch the CUDA-only Cake GDP kernel, which needs FlashInfer. |
| 4 | They start engines with other models: one needs eight GPUs and three were not run to completion. |
| 3 | They need AITER to quantize test weights. This build does not use AITER. |
| 1 | It expects Nano's activation to be unsupported by the shared MoE code, but `6a8840d` added that support. |

Another 1,098 cases were skipped, mostly because they require CUDA or gfx950;
all 871 `rocm_fp32_router_gemm` cases are gfx950-only. This rerun covered R25
only. To reproduce the count, run these files:

- `tests/kernels/moe/test_ocp_mx_moe.py`
- `tests/kernels/test_gate_linear_rocm_dispatch.py`
- `tests/kernels/test_rocm_fp32_router_gemm.py`
- `tests/models/mistral/test_mistral_large5.py`

Install `tblib` from `requirements/test/rocm.txt` and keep `tests/conftest.py`
enabled. `test_mxfp4_loading_and_execution_moe` downloads configuration and
tokenizer files, so unset `HF_HUB_OFFLINE` for it unless they are cached. The
Quark emulation tests compile an extension on first use; if that fails, add the
ROCm `include` and `lib` directories to `CPATH` and `LIBRARY_PATH`.

The `ty` pre-commit hook also fails. It reports 21 diagnostics: 5 warnings and
16 static type errors, 9 of them from the original release and 7 from the RDNA3
work. Ty checks annotations without running the code, and none of these errors
is linked to a known runtime failure.

### Porting checks

When porting, compare the **ordered** sparse indices and raw output bits, not
only the selected set or final text. In testing, reordering identical winners
changed downstream results. Check graph and fallback paths separately, then
measure solo and concurrent generation, prefill at each length and capacity.
An isolated kernel speedup is not evidence of a faster server.
