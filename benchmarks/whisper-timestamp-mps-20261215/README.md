# Whisper timestamp rules on MPS: matched benchmark

Measured on 2026-12-15: Apple M1, 7 GPU cores, 8 GB unified memory,
macOS 27.0.1. This compares upstream `513676e5` with `eed6c2ae`, which adds
the Metal implementation of the timestamp operator introduced in #2231.

## Results

Warm median latency, seconds, Whisper-small.en FP16 with timestamps enabled:

| Measurement | Batch | Beam | Upstream | Metal timestamp rules | Latency reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decoder, encoder output cached | 1 | 5 | 0.7203 | 0.6169 | 14.4% |
| Decoder, encoder output cached | 8 | 5 | 3.2673 | 2.6910 | 17.6% |
| Decoder, encoder output cached | 8 | 1 | 1.8975 | 1.7486 | 7.8% |
| Encoder plus decoder | 1 | 5 | 1.3562 | 1.2510 | 7.8% |
| Encoder plus decoder | 8 | 5 | 8.5465 | 7.9738 | 6.7% |

All 128 requests produced exactly matching token IDs and scores within each
precision and configuration, including repeated requests, FP32 checks and
no-timestamp controls. The controls, which do not invoke this processor,
varied between 1.7% faster and 1.3% slower. FP32 has only one warm sample per
configuration and is included for correctness, not a performance claim.

The complete FP16 decoder cohort has 1,070 synchronizations upstream versus
722 with this change, with identical GEMM, GEMV and TopK counts. These are
whole-process counters, including encoding and both timestamp modes, not
per-token counts. Allocation bytes in the profiler are cumulative allocation
traffic, not peak unified memory.

## Method

- Model: `Systran/faster-whisper-small.en`, revision
  `d1d751a5f8271d482d14ca55d9e2deeebbae577f`. The same model files are loaded
  by both builds; model and library SHA256 values are in `metadata.json`.
- Release builds with MPS, Accelerate and Ruy enabled; MKL, oneDNN,
  OpenBLAS and OpenMP disabled. Apple Clang 17.0.0. One replica, four CPU
  threads, ordinary attention, max length 256, default suppressed symbols,
  deterministic beam search or greedy decoding. The prompt is `[50257]`
  with timestamps and `[50257, 50362]` for the control.
- Four fixed mel windows from the repository's JFK and Quilter speech
  fixtures, padded to `[4,80,3000]`. Batch 1 uses the first window; batch 8
  repeats the four windows twice. `features.npz` preserves the exact input;
  its decompressed little-endian float32 SHA256 is
  `ebc8d817b815f348aed3811055ef5ecb76b323afec2b7b0e8ed5ea88899610eb`.
- Each FP16 cohort runs baseline/candidate/candidate/baseline in separate,
  sequential processes. No competing build or model job ran during timing.
  Each process loads its model once and excludes the first call for each
  configuration. There are six warm samples per decoder configuration and
  four per encoder-plus-decoder configuration. Raw JSONL also retains the
  excluded first calls; these are not cold model-load measurements.
- Decoder measurements reuse completed encoder output. Full requests time
  fresh encoding plus decoding from the same mel features. Every timed
  phase waits for device completion. Loading, audio decoding, feature
  extraction and JSON serialization are excluded. Metal profiling is
  enabled for both variants.
- This small matched fixture establishes token and score parity for these
  requests; it is not a corpus-level WER evaluation.

## Reproduce

The production PR contains no benchmark data. This separate evidence branch
contains the harness, exact inputs, raw results, profiler logs and summary.
Use an idle Apple Silicon machine and a Python environment with NumPy.

Create two source worktrees at the revisions recorded in `metadata.json`.
For each worktree, initialize `third_party/cpu_features`,
`third_party/googletest`, `third_party/ruy` (recursively), and
`third_party/spdlog`, then configure and build:

```sh
cmake -S "$SOURCE" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DWITH_MPS=ON -DWITH_ACCELERATE=ON -DWITH_RUY=ON \
  -DWITH_MKL=OFF -DWITH_DNNL=OFF -DWITH_OPENBLAS=OFF \
  -DOPENMP_RUNTIME=NONE -DBUILD_TESTS=OFF
cmake --build "$BUILD" -j 4
```

Download the exact model revision once, or reuse an existing local snapshot:

```sh
hf download Systran/faster-whisper-small.en \
  --revision d1d751a5f8271d482d14ca55d9e2deeebbae577f --local-dir model
python reproduce.py \
  --base-source /path/to/base --base-build /path/to/base-build \
  --candidate-source /path/to/candidate --candidate-build /path/to/candidate-build \
  --model /path/to/model --output results
python summarize.py results
```

The runner compiles the identical C++ harness separately against each
version's headers and library, extracts the archived input, records hashes,
runs the ten processes sequentially, and verifies tokens and scores before
writing `summary.json`. `python summarize.py raw` independently verifies the
archived results. `reproduce.py` runs the same process order with portable
paths. Source paths in the native test XML are relative to the worktree.

## Regression checks

- Full native CPU/Metal suite: 651 passed, 33 skipped.
- New download-free Whisper integration test: 36 passed on each of
  Transformers 4.57.6 and 5.24.0, covering CPU FP32 and MPS FP32/FP16,
  batch-versus-single requests, repeated calls, beams 1/5, timestamp mode
  on/off, initial bounds 0/3 and an oversized value.
- Timestamp primitives: CPU FP32 and Metal FP32/FP16/BF16, including odd
  and full-vocabulary dimensions, finite and infinite masking values,
  fully masked timestamps, strict ties and signed/out-of-bounds ranges.
- Black, isort, flake8 and `git diff --check` passed.

`primitive.log` is an additional FP16 throughput microbenchmark from
`benchmark_mps timestamps`. Each iteration includes resetting the logits,
and the timing helper synchronizes around a group of dispatches. Its
averages are not isolated kernel or per-request latency.
