# NemoChonk Nano on four RX 7900 XTX GPUs

This fork targets low latency for one interactive user without giving up
long-prompt throughput or four concurrent 262,144-token sequences. R31 on
`feature/nemochonk-rdna3-r4` supports both Nano's built-in multi-token
predictor (MTP) and Red Hat's separate BF16 DFlash2 model. The target is
the original Nano checkpoint with MXFP4 routed experts in both cases.
This is not a stock vLLM release or a Flash configuration.

## Progress since R24

R24 reduced sparse attention spills. R25 shortened expert and router work,
R26 reduced the cost of drafting, and R27 improved routing and prefill overlap.
R28 improved four-stream decode and reduced the time to start a cached reply.
R29 shortened decode rounds with fewer clients and skipped unused draft work
on long prompts. R30 reduces communication during decode, with the largest
throughput gains at two and three active clients.

| Comparison | Four active streams, ~10K each (tok/s) | Prompt reuse |
| --- | ---: | --- |
| R24 → R25 | 406.9 → 403.8 | New prompts, no RAM cache |
| R25 → R26 | 406.1 → 418.1 | New prompts, RAM cache enabled |
| R26 → R27 | 418.8 → 432.5 | New prompts, RAM cache enabled |
| R27 → R28 | 432.4 → 462.8 | Replayed prompts, 96.6% reused |
| R28 → R29 | 460.2 → 465.5 | Replayed prompts, 96.6% reused |
| R29 → R30 | 461.2 → 477.3 | Replayed prompts, 96.6% reused |

Each row is a separate matched comparison. Prompts, cache state and draft
acceptance differ across rows. Do not compound the percentages or treat the
endpoints as a direct R24 versus R30 benchmark.

## Reproduce the environment

The reference machine ran Linux x86-64 with four 24 GiB `gfx1100` cards, each
negotiating PCIe 4.0 x16 under load. Check the upstream links as well as the
cards. Rank order and peer bandwidth matter on PCIe. Start with idle cards and
monitor memory and junction temperatures, especially for long prefills.

The measured server used a ROCm wheel built from `6a8840df20a9417bd0591cbf0ad2cbbef284ea4d`
with the R31 Python package and R27 `_rocm_C` extension overlaid. R28 through
R31 add no native operations, but the original wheel lacks both R27 HIP operations.
Build the wheel directly from R31 to reproduce the setup without an overlay. The
commands pin the main dependencies, not every transitive package. The reference used
`uv` 0.13.17, the ROCm 10.0 HIP compiler and RCCL 2.30.4. Install the matching
driver and development tools first.

```bash
set -euo pipefail
git clone --branch feature/nemochonk-rdna3-r4 \
  https://github.com/rfairburn/Mistral5-NemoChonk-Preview.git nemo-r31
cd nemo-r31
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

### Native MTP (R30 baseline settings on R31)

In the same shell, download the [Nano snapshot](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/734979ee6f2e51b194a223139ce58b00f7a6dde2)
with the Hugging Face CLI, or set `MODEL` to that complete local snapshot.
Run the server directly; a model manager is not required. `0,1,3,2` is the
tested device order, not a universal optimum. Adjust both masks together.

```bash
MODEL=$(hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 734979ee6f2e51b194a223139ce58b00f7a6dde2)
export HIP_VISIBLE_DEVICES=0,1,3,2 CUDA_VISIBLE_DEVICES=0,1,3,2
unset NCCL_PROTO NCCL_ALGO GPU_MAX_HW_QUEUES
export DEBUG_HIP_DYNAMIC_QUEUES=0 NCCL_TUNER_PLUGIN=none
export HSA_TOOLS_DISABLE_REGISTER=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256 VLLM_ROCM_USE_RDNA_FUSED_MQA_PREFILL=1
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
cache="${XDG_CACHE_HOME:-$HOME/.cache}/nemo-r31-mtp-gfx1100"
export VLLM_CACHE_ROOT="$cache/vllm" TRITON_CACHE_DIR="$cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
vllm serve "$MODEL" \
  --host 127.0.0.1 --port 8000 \
  --served-model-name Mistral-5-Nano-NemoChonk-95B-A7B-MXFP4 \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --tensor-parallel-size 4 --decode-context-parallel-size 4 \
  --max-model-len 262144 --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --long-prefill-token-threshold 6144 \
  --kv-cache-memory-bytes 1811939328 --kv-offloading-size 48 \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --enable-per-request-metrics --enable-prompt-tokens-details \
  --enable-force-include-usage --max-logprobs 0 \
  --compilation-config.mode 3 --compilation-config.cudagraph_mode FULL_DECODE_ONLY \
  --compilation-config.cudagraph_capture_sizes '[1,2,4,8,12,16]' \
  --speculative-config.method mtp --speculative-config.num_speculative_tokens 2 \
  --speculative-config.draft_lm_head_quantization int4_per_group_32_asym \
  --speculative-config.draft_sample_method probabilistic
```

- Tensor parallelism splits the model over four GPUs. Decode context parallelism
  shards the attention cache across **those same four GPUs**, not another four.
  The 8,192-token scheduler budget chunks long prefills; it is not the context limit.
- The scheduler reserves room for competing requests by limiting each long prefill to
  6,144 tokens per step under contention. A solo request can use all 8,192.
  This lets a short request start sooner during a long read, but can delay
  the first response when several long prompts arrive together. Omit
  `--long-prefill-token-threshold` to favor the first long prompt instead.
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
- Set `DEBUG_HIP_DYNAMIC_QUEUES=0` only for this server, before HIP starts.
  On ROCm 10.0 this keeps stream-to-queue assignments stable. The model tries
  up to eight normal-priority streams at startup to find a mixer queue distinct
  from the main queue. It does not increase the hardware queue count or reserve
  a queue. If none is distinct, the first stream is used. This targets eager
  prefill overlap, not graph placement. Unset the variable to restore dynamic
  assignment. Static assignment alone can serialize both streams, so also
  unset it when reverting to an older build.
- The drafter stores a separate asymmetric INT4 head with one scale and zero
  point per 32 weights. Allow about 111 MiB extra per GPU for this copy.
  On the four-card decode path, ranks exchange BF16 draft logits before
  widening to FP32. The target verifies with its original head and the same
  probabilistic sampler. Draft acceptance and sampled text can change.
- Two draft tokens give three target verification rows per user. Several
  kernels specialize for 3 or 12 rows; these are not the CLI capture list.
  Use separate compiler caches per build and exclude initial compilation and
  graph capture from warm timings.
- Let RCCL choose its protocol and algorithm. Forcing low-latency mode changed
  BF16 reduction results in testing and made some large transfers slower.

From another shell, check `curl -fsS http://127.0.0.1:8000/health` and
`curl -fsS http://127.0.0.1:8000/v1/models`, then use the
[example requests](README.md#query-the-server) with the served name above.

### R31 DFlash2 trial

Use the same target, tokenizer and load format. Before setting offline mode,
download the [Red Hat drafter](https://huggingface.co/RedHatAI/NemoChonk-Nano-95B-A7B-Preview-speculator.dflash2)
and set these variables in the server shell:

```bash
DRAFT="$HOME/models/nemochonk-dflash2"
hf download RedHatAI/NemoChonk-Nano-95B-A7B-Preview-speculator.dflash2 \
  --revision 1c392949825fbed5ca5d949e6b348f065fa1eeb2 \
  config.json model.safetensors LICENSE.md --local-dir "$DRAFT"
export VLLM_MISTRAL_SP_RESIDUAL=0
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True,pinned_max_round_threshold_mb:8192
```

Use this allocator setting instead of the MTP export above.
Change the compiler cache directory to `nemo-r31-dflash2-gfx1100`. In the
MTP command replace `--config-format mistral` with `--config-format auto`
and set `--kv-cache-memory-bytes 2113929216` (2,016 MiB per GPU). Replace
the capture sizes and **all** speculative options at the end with:

```bash
  --compilation-config.cudagraph_capture_sizes '[1,2,3,4,5,6,8,9,12,16,18,27,36]' \
  --speculative-config "$(printf '{"method":"dflash","model":"%s","num_speculative_tokens":8,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","enable_adaptive_verification":false,"kv_cache_dtype":"auto","draft_load_config":{"load_format":"safetensors"},"num_speculative_tokens_per_batch_size":[[1,1,4],[2,2,5],[3,3,3],[4,4,2]]}' "$DRAFT")"
```

The allocator threshold saves 16 GiB by avoiding power-of-two rounding of
four roughly 12 GiB pinned allocations. It does not remove GPU queue stalls.
The **experimental** driver-backed host memory trial also set
`HSA_USERPTR_FOR_PAGED_MEM=0` and `HSA_SVM_FOR_PAGED_MEM=0` for this process
only. These are not portable ROCm interfaces. On the tested Linux
`7.0.0-48-generic` and ROCm 10.0 stack, aggregate GTT use reached 51.54 GiB
against an estimated 61.69 GiB shared ceiling. Do not add per-card limits
or assume other versions honor these switches. Check backing, headroom
and transfer integrity before using them. Omit both to use normal host memory.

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
| `4583a7f` (R26) | Quantize only the draft head to INT4 and gather small BF16 draft shards before widening | Reduce draft weight reads and inter-GPU traffic without changing target verification. |
| `b0dcfcf` (R27) | Pack exact router weight bits for ordered FP32 decode and select the mixer stream at startup | Cut router memory traffic and avoid serializing prefill work on one HIP queue. |
| `b02cbb2` (R28) | Reuse parser literals, change GDP graph capture order, extend sparse attention tuning and verify vocabulary shards locally | Start replies sooner and reduce exposed communication during decode. |
| `abab8f1` (R29) | Extend projection-first GDP capture and vocabulary sharding, and update only the two draft caches on intermediate prompt chunks | Shorten decode rounds for one to three clients and avoid computing draft outputs that prefill discards. |
| `17af690` (R30) | Extend calibrated TP reductions and combine sparse attention partials with one RCCL gather | Reduce communication latency during one- to four-client decode while preserving BF16 reduction order. |
| `810865e` (R31) | Add Nano DFlash2 taps, synchronize proposals and extend verification, prefill overlap and prefix offload | Keep eight trained proposals while verifying shorter prefixes and retaining the draft window on cache replay. |

## R31: DFlash2 trial

The target verifies 4, 5, 3 or 2 proposed tokens with one through four
active clients. Reducing the proposal itself changes the drafter's attention.
Ranks can disagree on scores and even sampled tokens, so they share rank
zero's candidate IDs, conditional scores and draws together before verification.
Ragged verification falls back to the ordinary sampler. Prefix replay requires
the full draft window alongside the target's attention and recurrent state.

In one matched start with the allocator threshold but **before** switching
to GTT, solo decode at 18K / 68K rose from 167 / 166 to 187 / 191 tok/s.
Two and three active clients at 18K reached 288 / 411 versus 269 / 385.
Four at 12K / 68K reached 505 / 497 versus 477 / 473. Four agents including
tool waits reached 311 versus 300. Fresh solo prefill at 16K / 66K / 164K
improved 1.0% / 3.5% / 3.0%. A late mixed arrival waited 250 ms longer
for its first token but finished 486 ms sooner.

These gains were not uniform. One earlier start lost 10–14% at three and
four clients. A real 18.6 s stall lowered pooled coding throughput by 12.2%
in the matched start above. A separate run stalled for 23.8 s. Both coincided
with GPU queue suspensions. Two GTT starts replayed the same coding requests
with a worst gap of 29 ms. A third restored all 16 expected prefix boundaries
and verified 12.31 GiB of cache transfers byte for byte. No queue suspension
was recorded on those three starts; this does not establish long-term reliability.

On the 24,570-position scoring suite, five native MTP passes reproduced
R30 (perplexity 1.85497). Five DFlash2 passes scored 1.85619, matching
native MTP with the same 512-token block geometry instead of 384. This
does not imply identical generated text. DFlash2 reported 1,077,549 tokens
of capacity. The integrated GTT build restored 99.85% on each return in
the eight-session rotation and 99.96% near the limit. Four simultaneous
262,144-token sequences completed without preemption. The longest observed
streaming gap at that limit was 866 ms with no queue eviction recorded.

## R30: faster decode, especially with two or three clients

For full target decode graphs, R30 extends the three-row TP gather and local
sum to 6, 9 and 12 rows. Sparse attention gathers BF16 partial outputs and
FP32 log-sum-exp values together. Each rank corrects only its four heads and
sums them in RCCL ring order. Startup checks each width against the stock
collectives across all ranks. Unmatched widths and unsupported paths keep the
stock operations. Launch settings, sampling, prefill and the draft head are
unchanged.

### Warmed R29 versus R30

We ran R29 then R30, then reversed the order on fresh starts. All 48 cached
pairs passed the compilation audit. Each used matched prompts, seeds and
cache counts, `temperature=1`, `top_p=1`, `min_p=0.005`, `ignore_eos=true`
and 1,024 output tokens per stream. Prefix reuse was 99.23% overall. Solo
rates use first to last visible content; concurrent rates and rounds use the
fully active interval. Last completion includes the drain through `DONE`.

| Cached workload | Generation tok/s | Change | Round ms | Last stream TTFT ms | Last completion s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Solo 16K | 162.9 → 168.0 | +3.1% | 12.03 → 11.66 | 186 → 187 | 6.47 → 6.28 |
| Solo 65K | 163.5 → 165.5 | +1.2% | 12.09 → 11.75 | 212 → 215 | 6.47 → 6.40 |
| Two × 16K | 256.3 → 273.3 | +6.6% | 15.13 → 14.25 | 368 → 371 | 8.30 → 7.82 |
| Three × 16K | 361.3 → 381.5 | +5.6% | 16.06 → 15.32 | 371 → 373 | 8.88 → 8.43 |
| Four × 10K | 461.2 → 477.3 | +3.5% | 16.75 → 16.33 | 400 → 399 | 9.33 → 9.03 |
| Four × 65K | 453.3 → 461.9 | +1.9% | 17.04 → 16.61 | 401 → 403 | 9.49 → 9.31 |

Rounds shortened in 48/48 pairs, throughput improved in 43 and last completion
improved in 44. At solo 65K, yield fell from 1.960 to 1.923 tokens per round.
Neither build showed a fully active engine stall or preemption, but visible
output gaps over 500 ms affected 3 → 6 of 120 requests, worst 1.90 → 2.49 s.

Fresh prefill was nearly flat across 20 warmed pairs with zero cache hits.
Solo engine rates at 16K, 65K and 164K were 12,066 → 11,992, 12,505 → 12,483
and 12,472 → 12,467 tok/s. Four-stream client rates at 10K and 65K were
10,864 → 10,858 and 11,838 → 11,846 tok/s.

### Tool waits and staggered arrivals

Four simulated agents each ran three turns with staggered starts and tool
waits of 0.32, 1.7, 3.6 and 5.3 s. Each request averaged 111,561 input tokens,
5,961 fresh. Two or three streams were generating for 61% of R29 wall time.
All eight matched cycles finished faster: 42.32 → 41.24 s on average, or
290.4 → 298.0 tok/s including waits. Mean request time fell 11.11 → 10.74 s,
but mean TTFT rose 939 → 964 ms. Gaps over 500 ms affected 69 → 67 of 96
requests; the worst grew from 601 to 724 ms.

Across eight separate staggered groups, the late request started at 231 →
207 ms and finished in 1.20 → 1.13 s. Two R29 runs had multi-second gaps on
the leading stream alongside host reclaim and GPU eviction counter increases.
Including them, lead completion averaged 8.41 → 7.07 s. In the six pairs
without eviction counter movement it was 7.39 → 7.07 s. These observations
do not establish a cause or a fix for the stalls.

## R29: shorter decode rounds and faster prefill

R29 extends R28's projection-first graph capture from 12 GDP rows to 3, 6 and
9 rows as well. With two proposals per request, the vocabulary-sharded verifier
now handles one to four requests. Seeds may be explicit, omitted or mixed:
the verifier uses the same per-request seeds as the stock sampler. Positive
`temperature`, unrestricted `top_k` and `top_p=1` are still required. One
unsupported row sends the entire batch to stock sampling.

For long prompts, the [Nano drafter](vllm/models/mistral/mistral_large5/nvidia/mtp.py)
can stop after writing the FP8 indexer keys and attention KV cache. On the
single-layer gfx1100 TP4/DCP4 path with the built-in offloading connector,
this requires an eager batch of at least 512 tokens, no requested proposals
and prompt tokens left for **every** request after the chunk. Final chunks,
mixed decode and graph replay still run the full drafter. The target model,
RCCL reductions and launch settings are unchanged.

### Warmed R28 versus R29

We ran R29 then R28 and reversed the order on fresh starts. Each start used
four groups per shape with the same prompts, matched seeds, `temperature=1`,
`top_p=1`, `min_p=0.005`, `ignore_eos=true` and 1,024 output tokens per stream.
The cached comparison includes 47 of 48 pairs. A compilation warning during
one R29 four-stream 65K group excluded that pair. Solo rates use first to
last visible content; concurrent rates and round times use the interval with
all streams active. Completion includes the drain through `DONE`.

| Cached workload | Generation tok/s | Round ms | Last stream TTFT ms | Mean completion s | Last completion s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Solo 16K | 160.4 → 164.6 | 12.26 → 11.90 | 189 → 192 | 6.57 → 6.41 | 6.57 → 6.41 |
| Solo 65K | 157.9 → 164.0 | 12.32 → 11.97 | 212 → 207 | 6.69 → 6.45 | 6.69 → 6.45 |
| Two × 16K | 249.7 → 256.6 | 15.74 → 15.14 | 373 → 367 | 8.45 → 8.22 | 8.54 → 8.32 |
| Three × 16K | 349.3 → 364.3 | 16.84 → 16.03 | 364 → 370 | 9.04 → 8.69 | 9.16 → 8.80 |
| Four × 10K | 460.2 → 465.5 | 16.97 → 16.72 | 405 → 406 | 9.19 → 9.11 | 9.38 → 9.30 |
| Four × 65K | 450.4 → 454.9 | 17.23 → 16.99 | 410 → 407 | 9.40 → 9.29 | 9.54 → 9.52 |

Rounds shortened in all 47 pairs, but throughput improved in 40. At four
streams and 65K, yield fell from 1.940 to 1.932 tokens per request per round.
Last completion was 72 ms slower on the reverse run, despite a 23 ms gain
across both orders. Cached first-token latency changed little. Across eight
staggered groups per build, the late request started at 214 → 215 ms and
finished in 1.23 → 1.17 s.

### Fresh prompts on warmed servers

Each row pools four matched groups per build with zero prefix hits and no
compilation during prefill. Solo engine rates use computed KV tokens divided
by time from scheduling to the first engine token. Client rates divide all
prompt tokens by time until **every** stream has visible output, including
queue and frontend time. Concurrent engine timers overlap, so we report the
mean per request rather than adding them to derive a group rate.

| Input per stream | Solo engine tok/s | Client tok/s | Last stream TTFT s | Mean engine prefill s/request |
| --- | ---: | ---: | ---: | ---: |
| Solo 16K | 11,452 → 12,021 | 11,124 → 11,656 | 1.483 → 1.415 | 1.441 → 1.373 |
| Solo 65K | 11,862 → 12,469 | 11,707 → 12,299 | 5.610 → 5.339 | 5.536 → 5.267 |
| Solo 164K | 11,821 → 12,471 | 11,715 → 12,352 | 14.000 → 13.278 | 13.874 → 13.151 |
| Four × 10K | — | 10,692 → 10,793 | 3.720 → 3.685 | 2.141 → 2.123 |
| Four × 65K | — | 11,640 → 11,842 | 22.566 → 22.181 | 11.066 → 10.845 |

Solo engine prefill improved 5.0–5.5%. Four-stream client rates improved
0.9–1.7%. Neither build showed an active stall or preemption during matched
cached generation. A separate unseeded R28 run stalled for 21.5 s while the
host reclaimed memory. That timing does not establish a cause or an R29 fix.

## R28: cached replies and concurrent decode

The [streaming parser](vllm/parser/engine/streaming_parser_engine.py) used to
compile the same literal patterns six times per request in this setup. It now
caches up to four ordered sets of compiled drop literals. Token IDs, configured
rules and stream state stay separate. This accounts for most of the improvement
in time to first visible token, not the increase in decode throughput.

For 12-row GDP decode, the graph captures the mixer projection before the
expert work on the other stream. The dependency edges stay the same. On the
tested HIP runtime this kept the mixer's RCCL reduction from queuing behind
the experts' second projection. The sparse attention path also uses the R24
workgroup layout for 2, 6 and 9 rows. Neither change needs extra hardware queues.

The [verifier](vllm/v1/worker/gpu/spec_decode/vocab_verifier.py) keeps each
rank's 65,536 FP32 target logits per row local. Three RCCL gathers exchange
block maxima, verification statistics and resampling candidates instead of
replicating all 262,144 logits. Grammar masks are sliced by rank, but the
`min_p` cutoff, normalization, random draws and token IDs remain global.
This is not `--enable-batch-sharded-sampling`; leave that option off.

In R28 the verifier handled pure decode with one or four requests and two
proposals each. It required **explicit seeds**, positive `temperature`,
unrestricted `top_k` and `top_p=1`. Temperatures and `min_p` could differ by
request. Unseeded requests used stock sampling in R28. Greedy requests,
logprobs, penalties, logit bias and bad words still trigger whole-batch
fallback in R29. These requests still benefit from parser reuse.

### Warmed R27 versus R28

Prime the model, graphs and prompt cache on each build. Repeat the same prompts
with matched seeds, `temperature=1`, `top_p=1`, `min_p=0.005`, `ignore_eos=true`
and 1,024 generated tokens per request. Check cached counts per request and
watch for new kernel compilation even after priming. The earlier uncached
prefill measurements below answer a different question. Dividing a reused
prompt's full length by first-token latency does **not** measure prefill speed.

| Workload | Generation tok/s | Round ms | Last stream TTFT ms | Mean completion s | Last completion s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Solo 16K | 154.5 → 157.2 | 12.69 → 12.42 | 596 → 200 | 7.22 → 6.71 | 7.22 → 6.71 |
| Two × 16K | 244.8 → 248.6 | 15.94 → 15.75 | 1,078 → 393 | 9.21 → 8.50 | 9.30 → 8.60 |
| Three × 16K | 343.7 → 344.1 | 17.05 → 16.90 | 1,498 → 403 | 10.20 → 9.23 | 10.43 → 9.35 |
| Four × 10K | 432.4 → 462.8 | 17.91 → 16.73 | 1,858 → 412 | 11.13 → 9.14 | 11.33 → 9.32 |
| Four × 65K | 425.3 → 455.4 | 18.15 → 16.99 | 1,845 → 437 | 11.24 → 9.34 | 11.44 → 9.50 |
| Solo 65K | 151.3 → 156.4 | 12.76 → 12.49 | 605 → 223 | 7.37 → 6.76 | 7.37 → 6.76 |

We ran R28 then R27, then reversed the order on fresh starts. Each start
measured four groups per shape. One 65K four-stream pair is excluded from
the warmed table: two MoE kernels compiled during R28 admission. Including
it, the last stream started at 1,862 → 581 ms. Solo generation uses first
to last visible content. Concurrent rates and round times use only fully
active intervals. Completion includes stream drain through `DONE`, including
one 1.33 s tail on R27 and a 477 ms tail on R28.

Four-stream throughput improved 8.1% and 7.5% at 10K and 65K on the first
comparison, then 6.0% and 6.7% on the repeat. At 10K both builds averaged
1.936 tokens per request per round. Shorter rounds drove the gain. No
preemptions or active stalls were observed in these comparisons. This does
not rule out intermittent pauses: a separate control run stalled for 15 s.

With staggered arrivals and reused prompts, the ongoing reply, long reader
and late request averaged 577 → 196, 842 → 235 and 762 → 220 ms to first
token. The late request finished in 1.75 → 1.23 s. Its mean longest visible
gap rose from 22 to 24 ms. These are eight trials, not latency guarantees.

### Warmed prefill with new prompts

Solo engine prefill was within 0.4% of R27 at all three lengths. Clients saw
larger improvements, especially on shorter prompts where parser setup takes a
larger share of the time to first token. These comparisons use saved R27
measurements and new R28 measurements, not alternating runs on the same day.

To separate engine work from request handling, use vLLM's computed KV token
count divided by the time from scheduling to the first engine token. This
excludes time in the queue and most frontend work. For a single request at a
time, pool the deltas of `vllm:request_prefill_kv_computed_tokens_sum` and
`vllm:request_prefill_time_seconds_sum` across the measured requests.

| Solo input | Requests per build | R27 engine tok/s | R28 engine tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| 16K | 2 | 11,393 | 11,407 | +0.12% |
| 65K | 7 | 11,870 | 11,876 | +0.05% |
| 164K | 1 | 11,762 | 11,806 | +0.37% |

These separate probes used 48 output tokens and no prefix hits. R27's saved
measurements included queue tracing; R28 used the same prompts without that
instrumentation. Only probes after priming and the last observed compilation
in the probe sequence are included. The small differences do not establish
an engine speedup. For concurrent requests, prefill intervals can overlap;
summing them would not give the group's elapsed time.

The client rate below is total prompt tokens divided by elapsed time to the
first visible token on **all** streams, pooled across groups. It includes
request handling, queuing and parsing. The last column gives the mean of
that elapsed time. R27 did not record separate engine timings for these
four-stream groups, so the rate changes are not GPU speedups.

| Input per stream | Groups R27 / R28 | R27 client tok/s | R28 client tok/s | Change | Last stream TTFT s, R27 → R28 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Solo 16K | 6 / 6 | 8,739 | 11,089 | +26.88% | 1.888 → 1.488 |
| Solo 65K | 3 / 3 | 10,915 | 11,722 | +7.39% | 6.016 → 5.602 |
| Solo 164K | 3 / 2 | 11,343 | 11,686 | +3.03% | 14.459 → 14.035 |
| Four × 10K | 6 / 6 | 8,338 | 10,763 | +29.08% | 4.769 → 3.695 |
| Four × 65K | 3 / 1 | 11,223 | 11,660 | +3.89% | 23.405 → 22.528 |
| Four × 261K | 1 / 1 | 10,880 | 10,988 | +1.00% | 95.851 → 94.904 |

Both builds used the same prompts and seeds, no prefix hits and 1,024 output
tokens per stream, except for the saved near-capacity checks (128 each).
We excluded startup, priming and any first-token window that might include
kernel compilation. On R28 this excluded two 164K runs and three four-stream 65K
runs. The remaining four-stream 65K result required priming that shape with
different prompts. Treat both long four-stream results as single observations.

On R28 the mean time from scheduling to the first engine token per request
was 2.127 s at four × 10K and 11.054 s at four × 65K. Mean queue time was
0.719 s and 4.416 s, respectively. No measured group had a preemption.

## R27 router and stream placement

The 512 × 3,072 routers keep their original FP32 weights. At load time the
model checks that every weight has zero low 16 bits. Only then does it pack
pairs of upper halves for decode, using 3 MiB per gate (87 MiB per GPU for
29 gates). The HIP kernel restores each FP32 value and accumulates in the
same order as the Triton kernel. It handles 1–16 BF16 input rows on gfx1100.
Prefill and ineligible gates retain the previous paths. Compatible reloads
refill the same allocation for graph replay. An inexact FP32 reload falls
back to the original router before capture. After capture it requires a
restart because the graph still references the packed weights.

In a separate instrumented run, all four ranks captured the native kernel for
29 gates at both 3 and 12 rows. During prefill, 252 of 2,968 sampled R26
mixer/expert pairs shared a hardware queue and serialized. On R27 all 3,024
pairs overlapped on distinct queues. Across ten uncached 65K prompts, pooled
prefill rose from 10,627 to 10,954 tok/s. The range narrowed from
9,459–10,979 to 10,928–10,993. These runs measure prefill consistency, not
how queues are assigned during graph replay. Each GPU still had five compute
queues including the runtime utility queue, with median idle utilization 0%.

### R27 results

Three fresh server starts per build, each with four solo requests, two groups
of four 10K prompts and one group of four 65K prompts. Each reply generated
1,024 tokens. Rates pool tokens and time across starts. Four-way decode counts
only intervals with all four generating; finish time includes prefill and drain.
Both builds used the same 6,144 competing-prefill cap and probabilistic MTP2.

| Workload | Prefill tok/s R26 → R27 | Decode tok/s R26 → R27 | Round ms R26 → R27 | Mean finish s R26 → R27 |
| --- | ---: | ---: | ---: | ---: |
| Solo, 16K–164K | 10,380 → 10,831 | 151.9 → 154.7 | 12.85 → 12.49 | 13.06 → 12.68 |
| Four × 10K | 8,160 → 8,338 | 418.8 → 432.5 | 18.46 → 17.95 | 14.69 → 14.24 |
| Four × 65K | 11,107 → 11,223 | 411.8 → 425.0 | 18.77 → 18.27 | 33.48 → 32.93 |

Solo yield fell from 1.953 to 1.934 tokens per round. At 164K alone, rounds
were 2.8% shorter but generation fell from 153.6 to 152.1 tok/s. Across six
mixed trials, the late request's mean time to first token fell from 2.70 to
2.60 s and the reader's from 7.07 to 6.77 s. The lead reply finished in
12.74 instead of 13.23 s after its first token. Its mean longest pause fell
from 613 to 589 ms. These are small samples, not latency guarantees.

## R26 results and scheduling choice

R26 shortens the draft and verification cycle. Across eight matched solo
requests, generation rose from 142.9 to 149.6 tok/s (+4.6%) even though yield
fell from 1.96 to 1.93 tokens per round. Rounds shortened from 13.69 to
12.89 ms. With four active 10K streams, rounds fell from 19.39 to 18.62 ms.

Both builds used the 48 GiB RAM cache. Prompts were uncached, with 1,024
output tokens per request and the sampling and timing method below. Counts
are requests or simultaneous groups per build. Rates are aggregate tok/s;
finish time includes prefill and the last stream's output.

| Input per request | Count | Prefill R25 → R26 | Decode R25 → R26 | Mean finish R25 → R26 |
| --- | ---: | ---: | ---: | ---: |
| Solo 16K | 4 | 8,807 → 8,459 | 144.0 → 152.0 | 8.98 → 8.68 s |
| Solo 65K | 2 | 10,694 → 10,719 | 141.4 → 147.4 | 13.38 → 13.07 s |
| Solo 164K | 2 | 10,288 → 11,234 | 142.5 → 147.0 | 23.12 → 21.56 s |
| Four × 10K | 4 | 8,394 → 8,457 | 406.1 → 418.1 | 14.98 → 14.57 s |
| Four × 65K | 1 | 11,279 → 11,052 | 403.6 → 410.6 | 33.17 → 33.57 s |

One slow R25 164K prefill and one slow R26 16K prefill are included. The
other R25 164K run reached 11,357 tok/s. These small samples do not establish
a solo prefill improvement.

### Why limit a competing prefill to 6,144 tokens?

The goal is to let a short request start while another agent reads a long
prompt. In the mixed test, a 65K prompt arrived 550 ms into a streaming
reply, then a short request arrived 320 ms later. The two pre-R26 columns
use the **same** INT4 and BF16 transport build, changing only the threshold.
All columns keep the 8,192-token batch budget. Only the last two columns
isolate scheduling; the table above uses the final R26 implementation.

| Measurement | R25 uncapped | Pre-R26 uncapped | Pre-R26 capped at 6,144 |
| --- | ---: | ---: | ---: |
| Short request to first token | 6.07 s | 6.22 s | 2.67 s |
| Long reader to first token | 6.40 s | 6.56 s | 7.04 s |
| Ongoing reply, first to last token | 13.18 s | 12.64 s | 13.21 s |
| Four × 65K, first / last stream starts | 8.46 / 23.29 s | 8.45 / 23.24 s | 9.82 / 23.71 s |
| Four × 65K, prefill tok/s | 11,279 | 11,302 | 11,076 |

The cap saved the late request 3.55 s on average at a cost of about half a
second each for the other two requests. It delayed the first of four long
replies by 1.37 s. We ran four mixed trials and two four-prompt groups per
pre-R26 setting; R25 ran two and one. The 2% lower group prefill rate is
an estimate, not a fixed penalty. The cap is inactive for solo work.

For simultaneous long context rebuilds, consider uncapped scheduling. With
four cold 261K prompts the first and last streams started at 25.66 and
94.31 s on uncapped pre-R26 versus 32.19 and 97.60 s on capped final R26.
This was one run each on different builds, not a scheduler-only comparison.

## Historical R24 versus R25 methodology

The R25 comparison used warm servers in R24, R25, R25, R24 order. Warm up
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

R30 matched the stock captured operations bit for bit on 9,944,285,184 TP
and 389,971,968 sparse attention BF16 outputs across four GPUs. Each width
covered 68 TP and eight attention sites per rank. This checks those operations
and inputs, not end-to-end determinism. Five uncached passes on the historical
24,570-position Python corpus matched R29's per-file mean negative log likelihood
and top-1 counts exactly (perplexity 1.854974, top-1 84.4404%). The separate
3,386-position checks, tools and vision also matched R29.

Both builds answered all 64 sampled retrievals correctly. Greedy retrieval was
63/64 on R29 and 64/64 on R30. The miss returned the next record's key; these
runs do not establish an accuracy improvement. R30 recalled 24/24 codes across
eight rotating sessions with 99.85% reuse on return. Four concurrent near-limit
requests reused 1,041,408 of 1,042,842 tokens, generated 4,096 tokens without
preemption and sustained 454.0 tok/s fully active (676 ms last TTFT).

R29 matched R28 on target scores at 3,386 positions, tools, vision and prefix
reuse. Separate diagnostic runs matched 225,426,432 bytes across both draft
caches and 6,383,370,240 BF16 values across the GDP graph branches. The live
verifier matched stock sampling on 5,021,368,320 raw and as many processed
FP32 logits and 12,643 valid token IDs, including omitted and mixed seeds.

Across two starts per build, sampled retrieval scored 64/64 on both. Greedy
retrieval scored 64/64 on R28 and 63/64 on R29. Repeating the affected cohort
with matched cache reuse gave 96/96 versus 95/96. Repeating just the affected
greedy case gave 10/18 versus 16/18 under four-client load and 7/12 versus
10/12 solo. The same case also missed on an R27 reference path. These small,
correlated samples establish neither a regression nor a fix.

R29 recalled 24/24 codes across eight rotating sessions with 99.85% reuse on
revisits. Near capacity it reused 1,041,408 of 1,042,842 prompt tokens and
generated 4,096 tokens at 443.6 aggregate active tok/s without preemption.
The last stream started at 689 ms and the last reply finished at 9.92 s.

R28 matched R27 on target scores at 3,386 positions, tools, vision and prefix
reuse. Both hit 32/32 greedy and 32/32 sampled lookups. A separate instrumented
run compared the new verifier with stock sampling on the same live inputs.
All 2,639,265,792 raw and as many processed FP32 logits matched bit for bit,
as did the counts and 6,516 valid sampled IDs. The check included grammar masks,
mixed temperatures and returning to the optimized path after stock fallback.
This does not imply identical generated text across independent server runs.

A separate graph check compared the overlapped GDP projection, local expert
outputs and both RCCL reductions with serialized computations on the same
inputs. Across 510 four-stream replays at 10K and 65K, all 4,512,153,600 BF16
values matched bit for bit. The check did not repeat the stateful GDP update
or include diagnostic work in performance measurements.

R28 recalled all 24 codes across eight rotating sessions and reused 99.85% of
prompt tokens on revisits. Four near-full prompts reused 1,041,408 of
1,042,842 tokens. The replay generated 4,096 tokens at 444.0 aggregate active
tok/s without preemption. All four streams had started by 700 ms and the
last reply finished at 9.96 s.

R27 matched R26's target scores across 3,386 positions, tool, vision and
prefix checks. The native router matched Triton bit for bit for all 29
checkpoint gates at 1–16 rows. Both full lookup runs on the final build
were exact on 32 greedy and 32 sampled cases each. A prior integration
revision missed one greedy case. That case was exact on R26 and final R27
in 32 four-way and eight solo repeats each; the miss remains unexplained.
A separate diagnostic ran both routers on the same live inputs during lookup
and replay. All 282,943,488 FP32 values per rank matched bit for bit on four
ranks. This checks the router, not determinism of the whole engine.

R27 recalled 24/24 codes across eight rotating sessions with 99.85% prompt
reuse on revisits. In one near-full run per build, four prompts totaled
1,042,842 tokens. The fourth reply started at 97.60 s on R26 and 95.85 s
on R27. Replay reused 1,041,408 tokens and generated four 1,024-token replies
without preemption at 397.1 vs 418.4 aggregate active tok/s.

On R26, tool and vision checks passed and target scores matched R25 over
3,386 positions in small batches. Exact lookup passed 32/32 greedy and
32/32 sampled cases. Eight rotating sessions recalled 24/24 codes with
99.85% prompt reuse on revisits. Four near-full prompts totaled 1,042,842
input tokens; replay reused 99.86% and generated 1,024 tokens per stream at
397.1 aggregate active tok/s without preemption. Target scoring does not
establish identical draft proposals or sampled text.

In sampled R24/R25 comparisons, 232,818,063,360 values matched with no observed
differences. The unchanged mixed GDP path was not part of that count. Scoring
matched on 24,570 positions; tool, vision and prefix-reuse checks passed.
Fresh lookup checks scored 601/720 versus 607/720. This is not proof of
equivalence.

### Regression tests

On R30, all 13 focused GPU checks passed, including four-rank calibration,
fallback and graph replay. The sampler and draft worker suite passed 202 tests
with six CUDA-only skips. Broader model and kernel tests passed 225 cases,
including eight additional ML5 cases, with the same 18 failures as R29. The
separate draft-head suite retained five passes, four failures and four skips.

On R29, 202 focused sampler and draft worker tests passed and six CUDA-only
cases skipped. The broader model, kernel and draft-head runs matched R28's
pass, failure and skip counts, including the same failing cases.

On R28, 86 focused sampler tests passed and six CUDA-only cases skipped.
The focused parser run passed 403 tests, including the four literal reuse
cases. The same 15 Mistral tool-call tests failed on R27 and R28. Broader
parser replay suites also failed collection on both revisions because of
missing test builders. The live tool checks do not cover all of those cases.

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
all 871 `rocm_fp32_router_gemm` cases are gfx950-only. On R26 the same files
had 208 passes, 18 failures and 1,099 skips. The eight-GPU case skipped;
the other three model cases failed on both builds (one Triton compilation
error and two missing offline snapshots). The other 15 failures matched R25.
R27 added nine passing gate tests. R27 and R28 both had 217 passes, the
same 18 failures, 1,099 skips and five deselections. Run these files:

- `tests/kernels/moe/test_ocp_mx_moe.py`
- `tests/kernels/test_gate_linear_rocm_dispatch.py`
- `tests/kernels/test_rocm_fp32_router_gemm.py`
- `tests/models/mistral/test_mistral_large5.py`

Install `tblib` from `requirements/test/rocm.txt` and keep `tests/conftest.py`
enabled. `test_mxfp4_loading_and_execution_moe` downloads configuration and
tokenizer files, so unset `HF_HUB_OFFLINE` for it unless they are cached. The
Quark emulation tests compile an extension on first use; if that fails, add the
ROCm `include` and `lib` directories to `CPATH` and `LIBRARY_PATH`.

In `tests/v1/worker/test_gpu_draft_lm_head.py`, all five new INT4 and shard
ordering cases passed. Four existing FP8 cases failed on both builds because
no supported FP8 kernel was available, and four NVFP4 cases skipped. R27
and R28 matched R26 on all 13 cases.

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
