# T5Gemma2 MPS mixed-precision measurements

Reproduction tools and recorded results for OpenNMT/CTranslate2 #2176. Model
weights and binary logit captures are not included. The paused encoder-scale
converter correction is excluded from these results.

## Build and model artifacts

- Upstream base: `af9cb4e85b0a25f9e8fcf743fca1d3675be4cb3f`.
- Refreshed precision branch: `fbeb9784990b0a8ba7b5a4edb43c422c0128c031`.
- Corrected masking: #2175 at `ae6f3ccf86ae0a33c6e4bb68de8f9989f206cf56`.
- Local verification merge: `3d134b9e4b0433513cea39ae40bc6c26deaf861e`.

The published precision branch remains independent of #2175 until that PR
merges. To reproduce the combined measurements, check out the precision
branch, merge the masking branch locally, and build Release with MPS enabled,
Accelerate and Ruy enabled, and MKL, oneDNN and OpenMP disabled. The standalone
precision branch is also tested without the masking change.

Convert `jordimas/t5gemma-2-270m-270m` at revision
`dfb6d0d619d8e6d42f279a6197abb90dec0137c1` using the source package from that
verification checkout:

```sh
ct2-transformers-converter --model jordimas/t5gemma-2-270m-270m \
  --revision dfb6d0d619d8e6d42f279a6197abb90dec0137c1 \
  --quantization float32 --output_dir model-float32
ct2-transformers-converter --model jordimas/t5gemma-2-270m-270m \
  --revision dfb6d0d619d8e6d42f279a6197abb90dec0137c1 \
  --quantization float16 --output_dir model-float16
```

The standard FP16 conversion loads source weights as FP16. Both artifacts
retain the upstream converter's encoder scaling behavior. The stored FP16
artifact preserves normalization scales in FP32 as proposed in #2176.

## Correctness reproduction

```sh
python qualify.py correctness --model model-float32 --device cpu \
  --compute-type float32 --output cpu-float32.json
python qualify.py correctness --model model-float32 --device mps \
  --compute-type float32 --output mps-float32.json
python qualify.py correctness --model model-float16 --device mps \
  --compute-type float16 --output mps-float16.json
```

The worker captures complete vocabulary logits for four prefix positions on
eight padded prompts twice, then runs greedy and beam-2 generation up to 32
tokens with normal EOS termination, twice each. Compare exact output tokens
and CPU/MPS logits. Gates used: maximum logit error < 0.01, worst-row RMS
< 0.002, 32/32 argmax positions and 32/32 complete sequences equal to CPU.
Repeat logits must be identical. The unchanged runtime at the masking head
is a separate control; its FP16 generation fails with an invalid token ID.

The additional `reference` worker loads the original checkpoint with FP32
eager attention and initializes nonpersistent embedding scales from their
original scalars. Existing converter/source differences affect CPU as well;
these results establish backend parity on the same converted models and do
not claim to resolve that separate converter issue.

## Latency and memory reproduction

```sh
export VECLIB_MAXIMUM_THREADS=2
python qualify.py timing --model model-float16 --compute-type float16 \
  --case 2 --output timing-case2-float16.json
clang++ -std=c++17 -dynamiclib -O2 -framework Foundation -framework Metal \
  memory.mm -o memory.dylib
python qualify.py memory --model model-float16 --compute-type float16 \
  --case 2 --output memory-case2-float16.json
```

Repeat timing in two fresh processes per precision and case, alternating
FP32/FP16 order. Cases 0/1/2 are single inputs of 32/128/512 source tokens,
beam 1. Case 3 is a padded pair of 185/348 tokens, beam 2. Every request
produces exactly 32 output tokens per input. Each timing worker runs one
first request and three warm repetitions. Model loading is excluded and
reported separately. The first request is process-cold after loading, not
a reboot or an OS file-cache flush. First-token latency uses a streaming
callback for beam 1; beam 2 reports full request latency. Decode throughput
counts the 31 tokens after the first token. Full request throughput includes
encoding and must not be described as isolated decoder throughput.

Timing workers do not sample memory or enable profiling. Run memory workers
separately: two requests per fresh process, same workload. `memory.mm` reads
the kernel-maintained peak process physical footprint through
`proc_pid_rusage` and samples Metal's current allocated size every 2 ms.
Metal peaks are sampled lower bounds. RSS, physical footprint and Metal
allocations overlap and must not be added together. These are process
measurements, not system-wide unified-memory or driver accounting.

All model workers run serially on an Apple M1 MacBook Air with seven GPU
cores and 8 GB memory. Raw samples, output tokens, hashes and summaries are
recorded alongside these tools. The model artifacts and runtime library are
identical between latency and memory workers. These are local checkpoint
measurements and do not establish general speedups for other models.
