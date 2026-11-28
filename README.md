# T5Gemma Intel throughput investigation

Diagnostic tooling for OpenNMT/CTranslate2 #2175, not a proposed runtime change.
Compare the exact Linux wheel from run 45992420951 (commit 40f8e6a) with 4.9.1
on one Intel host. Both processes use one FP32 model converted by 4.9.1 and the
same saved token IDs from the release gate's pinned SQuAD selection. This isolates
runtime changes from converter changes. The first run uses eight examples.
The manual inputs can select all 50 gate examples, one precision, packed MKL
alone and natural stopping alone for a focused follow-up. Defaults retain the
complete eight-example backend and fixed-length matrix.

`candidate_run` selects the exact wheel-producing Actions run. The historical
default is the reported upstream run. Other IDs are fetched from the fork and
use a model converted once with the candidate converter, shared by both
runtimes. The converter file, model, inputs and native libraries are hashed.
Do not compare absolute rates across experiments with different model hashes.

`candidate_run=46149015735:45992420951` compares the production candidate with
the exact unpatched masking runtime, using the candidate converter for the
one shared model. Baseline and candidate run metadata and wheel hashes are
both retained. The unpatched runtime source matches current PR #2175 head;
this comparison measures the CPU softmax change directly rather than inferring
its effect from the published-release gap.

For release-gate lifecycle qualification, use `gate-fixed` and `gate-natural`.
These start each measurement in a fresh worker with the gate's warm-up batch
(eight examples for a 50-example selection), then time the full selection.
The ordinary `fixed` and `natural` modes retain persistent paired workers for
operator investigations. Warm-up records are saved separately.
Use `operators=none` for repeated bare inference: the probe library is not
loaded and no phase timing is claimed. This is necessary for allocation-sensitive
performance conclusions; token-preserving interposition can still perturb heap
history and timing. `true` enables operator attribution and `false` phase timing.

The compared Python wheels both report version 4.9.1. Their native-library hashes
and the exact candidate Actions run identify them; do not use the version string
to conclude that the binaries are identical.

The two persistent processes alternate in measurement order and use two CPU
threads each. Both `int8_float32` and FP32 controls run. Modes are ordinary EOS stopping and exactly 64 decoder outputs
with EOS disabled. Backends are packed MKL, unpacked MKL and oneDNN, selected in
fresh processes because CT2 caches backend settings. Each result includes full
tokens, returned counts, request time, encoder time, decoder time, decoder call
count, active row steps and maximum decoder position. Fixed-work counters must
match between base and candidate or the run fails.

The Linux ELF timing hooks interpose existing encoder and decoder functions and,
when requested, Dense, attention MatMul, softmax, mask, Concat and Tile. Their exact symbols
are verified against both wheel libraries before use. Only entry/exit timing and
input dimensions are recorded; numerical operations are unchanged. Missing hooks
or overlapping times fail the run. Uninstrumented controls (fixed-length when
requested, otherwise natural stopping) must
produce identical token sequences and retain their own timing records. These
controls are not mixed with phase timings. The hook is Linux x86-64 diagnostic
code, not a portable CT2 API or a production profiling implementation.

Operator probes also record process minor and major faults around each operator.
Only one inference request runs in each worker process. Counts include its native
threads and describe cumulative faults, not peak memory. Encoder and decoder
timers include the rest of their operations; the probes check for missing hooks
and preserve full token outputs for the uninstrumented comparison.

The `heap_reuse` input selects diagnostic allocator controls. `true` fixes glibc
mmap and trim thresholds to 256 MiB only in worker environments. It does not
guarantee all allocations avoid mmap. `legacy-allocation` restores an unused
full-coverage length buffer's data allocation, fill and lifetime in the candidate
without changing corrected scores or softmax. This is an ablation, not proposed
production code. It does not reconstruct the old shape-vector allocation.
`candidate-ablation` uses the candidate binary for both labels and toggles only
that buffer allocation on the label called candidate. Its records explicitly
identify this comparison and require identical token output between conditions.

## Current execution status

The direct-copy replacement at `ae6f3ccf` passed four bare Intel qualifications
and is pushed to PR #2175. Three paired repeats per comparison use 50 pinned
prompts, the same candidate-converted model, two threads, `int8_float32`, beam
size two, maximum output length 64, fresh processes and an eight-example warm-up.
The probe library is not loaded.

| Baseline | Backend and mode | Before tokens/s | Fixed tokens/s | Change |
| --- | --- | ---: | ---: | ---: |
| Unpatched masking PR | MKL, fixed 64 | 48.478 | 95.560 | +97.12% |
| Unpatched masking PR | MKL, natural | 47.144 | 97.117 | +106.00% |
| Published 4.9.1 | MKL, natural | 66.601 | 106.973 | +60.62% |
| Published 4.9.1 | oneDNN, fixed 64 | 40.268 | 83.699 | +107.86% |

Both direct PR comparisons preserve exact tokens in every repeat: 3,200 in
fixed mode and 2,962 with natural stopping. Fixed request latency drops from
66.009 to 33.487 seconds; natural latency drops from 62.828 to 30.499 seconds.
Fixed minor faults fall from 18,784,062 to 2,183,484, with zero major faults.

Different rows use separate Intel allocations; absolute rates do not rank
backends. Natural output counts against 4.9.1 differ (2,909 versus 2,962), so
that row is not a pure fixed-work comparison. The unpatched PR comparisons
isolate the copy change with identical tokens. The full upstream release gate
is rerunning; these measurements do not pre-claim its result.

[Paired samples, hashes and run links](benchmarks/direct-merge-qualified.json)
are retained here, with raw hypotheses, prompts, logs and provenance in the
linked Actions artifacts. No model weights or raw corpus are committed.

### Investigation history

Linux timing, operator and page-fault probes have completed on Intel. Six paired
packed-MKL fixed-work measurements reproduced an 11.02% throughput drop; the new
mask itself took only 4.196 ms for the complete request. A further copy breakdown
localized most extra time to Tile and Concat. The default page-fault probe
records about 16.3 million minor faults in baseline versus 19.4 million in PR.
The allocation ablation has now completed: with the same candidate binary and
identical token output, restoring the removed length-buffer allocation improved
median fixed-work throughput by 12.89% over six paired requests. Tile minor
faults fell from about 5.71 million to 2.94 million. One late allocation-off
request became fast, so allocation history and raw variability remain relevant.
This diagnostic allocation is not a production fix. The first production
candidate restored useful CPU length-aware softmax but failed repeated bare
qualification: natural throughput was 56.814 versus 45.146 tokens/s (-20.54%)
against 4.9.1. Against the unpatched masking runtime it changed fixed throughput
by -0.25% and natural throughput by -1.86%. The profiled natural result went in
the opposite direction; do not use it as a production improvement claim.

That candidate is retained on `fix/t5gemma-cpu-attention-throughput` for
reproducibility and was not pushed to PR #2175. The replacement candidate,
`fix/t5gemma-cpu-kv-merge` at `ae6f3ccf`, copies encoder memory directly into
the final merged CPU beam buffer, avoiding the intermediate Tile allocation
and duplicate copy. Masks and softmax are unchanged. CPU, Metal and focused
Python tests pass; 42 small-model FP32/INT8 requests match unpatched tokens,
logits and scores bit for bit. Its standard Linux wheel and repeated bare
Intel inference have now passed qualification as recorded above.
The standalone 50-example natural-stopping run and focused profiles completed;
the initial full backend matrices were interrupted deliberately to save partial
results before timeout and must not be reported as completed CI qualification.

The Intel hardware check fails early on an AMD runner. Explicitly selecting
`require_intel=false` permits a labeled same-host backend control on another CPU;
it can help isolate MKL dependence but does not qualify the Intel issue. The
workflow is manually dispatched and supports the Ubuntu 22.04 and 24.04 pools.
A successful AMD run is not evidence that the Intel issue is fixed. All raw data, wheel provenance,
dependency versions and hardware information are uploaded. No PR is merged or
closed by this workflow.
