# T5Gemma2 MPS precision refresh

Checkpoint: `jordimas/t5gemma-2-270m-270m`, revision
`dfb6d0d619d8e6d42f279a6197abb90dec0137c1`. FP32 and FP16 are freshly
converted with the refreshed #2176 Python package and the converter changes
already merged through #2174. The FP16 conversion uses the normal
`load_as_float16=True` option. The FP32 conversion loads the checkpoint's
original BF16 tensors through the standard converter. Conversion logs and
SHA-256 hashes are retained beside this protocol.

The production branch is #2176 plus upstream `af9cb4e8`. Corrected masking is
qualified in the separate local integration commit `3d134b9e`, which combines
that precision branch with #2175 at `ae6f3ccf`. The integration commit is not
pushed to #2176 while #2175 remains open. Its unmodified pre-precision control
is the exact library built from `ae6f3ccf`.

## Correctness

Eight recorded public SQuAD prompts have lengths 185, 166, 178, 348, 233, 200,
293 and 110 tokens. Score a shared three-token prefix in a padded batch and
compare all four positions' complete vocabulary logits between CPU FP32 and
MPS FP32/FP16 using the exact freshly converted model files. The predeclared
backend gate is max absolute error below 0.01, worst-row RMS below 0.002,
all 32 argmax positions identical and all 32 complete generations identical.
Repeat the padded batch,
then compare complete greedy and beam-2 generations of up to 32 tokens, with
normal EOS termination, twice per configuration. Keep the control's errors
and invalid results; do not report them as valid performance improvements.

An additional independent, unpadded Transformers FP32 eager reference is
retained, with nonpersistent embedding scales initialized from their original
mathematical scalars in FP32. The existing upstream encoder converter saves
the rounded BF16 source buffer (25.25 instead of sqrt(640)); this already
causes CPU/source differences. Those source comparisons are diagnostic and
are not claimed to pass. The separate local encoder-scale correction is
paused at the user's request and is excluded from the qualified runtime,
converter and model artifacts. This qualification establishes backend parity
on the existing converter's outputs, not resolution of that converter issue.

After briefly generating diagnostic artifacts with the separate correction,
the model files were restored to their exact original standard-converter
bytes and SHA-256 verified. `standard-model-restoration.json` records the
checks. Completed correctness evidence for those original exact bytes is
reused. No real-model correctness test is weakened or declared a source-model
parity pass by ignoring the upstream discrepancy.

## Latency

Timing runs do not capture logits, enable CT2 profiling, preload libraries or
sample memory. Use source lengths 32, 128 and 512, greedily producing exactly
32 tokens, plus a padded two-source batch of lengths 185/348 with beam 2.
The length-512 source concatenates the recorded public token streams; these
are inference cost measurements, not quality tasks. Use one model instance,
one first request followed by three warm repetitions in each fresh worker.
Run two fresh workers per shape/precision with alternating FP32/FP16 order,
giving two first-request and six warm samples for each cell.
The first request is process-cold after loading, not a machine reboot or an
OS file-cache flush. Model loading is reported separately. Fix CT2 to one
worker and two CPU threads. The streaming callback marks the first generated
token for beam 1; it is not an isolated encoder/prefill measurement. Beam 2
reports full request latency without a callback. Preserve output IDs and
counts to distinguish execution cost from generation-length changes.

## Memory

Run memory measurements separately, with the same exact library, converted
model and workload. `memory.mm` reads `proc_pid_rusage(RUSAGE_INFO_V4)` and
`MTLDevice.currentAllocatedSize`; it does not interpose allocations or change
the runtime. Report the kernel-maintained lifetime peak process physical
footprint and peak RSS, including model loading, alongside Metal allocation
samples taken every 2 ms. The latter is a sampled lower bound, not an exact
allocation high-water mark. Do not sum physical footprint, RSS and Metal
allocations: they overlap on unified memory. The process footprint does not
measure system-wide driver memory or other applications' allocations.

Model/checkpoint workers execute serially on the 8 GB laptop. The interrupted
parallel attempt was not a successful qualification or a timing measurement.
Unused model downloads and obsolete build products were removed with an
explicit manifest in `../cleanup-2026-11-29/removal-manifest.json`.
