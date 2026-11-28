"""Real checkpoint precision qualification; run each command in a fresh process."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import threading
import time

import numpy as np


ROOT = Path(__file__).resolve().parent


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def host(x):
    import ctranslate2 as ct2

    return np.array(x.to_device(ct2.Device.cpu).to(ct2.DataType.float32), copy=True)


class Memory:
    def __init__(self):
        self.lib = ctypes.CDLL(str(ROOT / "memory.dylib"))
        self.lib.ct2_precision_memory.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self.stop = threading.Event()
        self.samples = []
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def sample(self):
        data = (ctypes.c_uint64 * 5)()
        if self.lib.ct2_precision_memory(data):
            raise RuntimeError("macOS memory measurement failed")
        self.samples.append(list(data))

    def run(self):
        try:
            while not self.stop.wait(0.002):
                self.sample()
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.sample()
        if self.error:
            raise self.error

    def result(self):
        assert len(self.samples) > 2
        assert max(x[2] for x in self.samples) > 0
        return dict(
            peak_process_physical_footprint_bytes=max(x[1] for x in self.samples),
            sampled_peak_metal_allocated_bytes=max(x[2] for x in self.samples),
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            samples=len(self.samples),
            pageins_at_start=self.samples[0][4],
            pageins_at_end=self.samples[-1][4],
            before_load=self.samples[0],
        )


def translator(args):
    import ctranslate2 as ct2

    return ct2.Translator(
        args.model, device=args.device, compute_type=args.compute_type,
        intra_threads=2, inter_threads=1,
    )


def correctness(args, inputs):
    t = translator(args)
    records = []
    arrays = {}
    # Mixed padded batch uses the same independently scored prefix for each row.
    # end_token=[] and min_decoding_length=0 leave the complete vocabulary intact.
    prefixes = [["▁The", "▁sky", "▁is"]] * len(inputs["correctness"])
    options = dict(
        beam_size=1, target_prefix=prefixes, max_decoding_length=4,
        min_decoding_length=0, end_token=[], return_logits_vocab=True,
    )
    for repeat in range(2):
        out = t.translate_batch(inputs["correctness"], **options)
        for i, row in enumerate(out):
            logits = np.stack([host(x).reshape(-1) for x in row.logits[0]])
            assert logits.shape[0] == 4
            arrays[f"r{repeat}_row{i}"] = logits
            records.append(dict(repeat=repeat, row=i,
                                finite=bool(np.isfinite(logits).all()),
                                nonfinite=int((~np.isfinite(logits)).sum()),
                                argmax=logits.argmax(-1).tolist()))
    # Preserve prefix evidence even if the old FP16 runtime later produces an
    # invalid token during unconstrained generation.
    np.savez_compressed(Path(args.output).with_suffix(".npz"), **arrays)
    save(str(args.output) + ".prefix.json", dict(records=records))
    generations = []
    for beam in [1, 2]:
        for repeat in range(2):
            out = t.translate_batch(
                inputs["correctness"], beam_size=beam,
                max_decoding_length=32, return_scores=True,
            )
            generations.append(dict(beam=beam, repeat=repeat,
                                    tokens=[x.hypotheses[0] for x in out],
                                    scores=[x.scores[0] for x in out]))
    return dict(records=records, generations=generations,
                prefixes=prefixes, effective_compute_type=t.compute_type)


def reference(args, inputs):
    import torch
    from transformers import AutoTokenizer, T5Gemma2ForConditionalGeneration

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = T5Gemma2ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager",
        local_files_only=True,
    ).float().eval()
    # Reinitialize nonpersistent embedding buffers at FP32 precision. Their
    # mathematical scalar is checkpoint configuration, not a BF16 tensor.
    with torch.no_grad():
        for module in model.modules():
            if hasattr(module, "scalar_embed_scale"):
                module.embed_scale.fill_(module.scalar_embed_scale)
    arrays = {}
    records = []
    prefix = ["▁The", "▁sky", "▁is"]
    with torch.inference_mode():
        for i, source in enumerate(inputs["correctness"]):
            ids = tok.convert_tokens_to_ids(source)
            decoder = [model.config.decoder.bos_token_id] + tok.convert_tokens_to_ids(prefix)
            logits = model(input_ids=torch.tensor([ids]),
                           decoder_input_ids=torch.tensor([decoder]),
                           use_cache=False).logits[0].float().numpy().copy()
            arrays[f"row{i}"] = logits
            records.append(dict(row=i, finite=bool(np.isfinite(logits).all()),
                                argmax=logits.argmax(-1).tolist()))
    np.savez_compressed(Path(args.output).with_suffix(".npz"), **arrays)
    return dict(records=records, dtype="torch.float32", attention="eager")


def timing(args, inputs, memory=False):
    case = inputs["timing"][args.case]
    records = []
    measure = Memory() if memory else None
    if measure:
        measure.__enter__()
    try:
        start = time.perf_counter()
        t = translator(args)
        loaded_seconds = time.perf_counter() - start
        if measure:
            measure.sample()
        for repeat in range(2 if memory else 4):
            first = []

            def callback(step):
                if not first:
                    first.append(time.perf_counter())
                return False

            start = time.perf_counter()
            out = t.translate_batch(
                case["sources"], beam_size=case["beam"],
                max_decoding_length=32, min_decoding_length=32,
                end_token=[], callback=callback if case["beam"] == 1 else None,
                return_scores=True,
            )
            end = time.perf_counter()
            tokens = [row.hypotheses[0] for row in out]
            assert all(len(row) == 32 for row in tokens)
            count = sum(map(len, tokens))
            records.append(dict(
                repeat=repeat, cold=repeat == 0, seconds=end-start,
                ttft_seconds=first[0]-start if first else None,
                decode_tokens_per_second=(31/(end-first[0])) if first else None,
                returned_tokens=count, tokens_per_second=count/(end-start),
                tokens=tokens, scores=[float(x.scores[0]) for x in out],
            ))
            print(json.dumps({k:v for k,v in records[-1].items()
                              if k not in ("tokens", "scores")}), flush=True)
        result = dict(case=case, records=records, load_seconds=loaded_seconds,
                      effective_compute_type=t.compute_type)
    finally:
        if measure:
            measure.__exit__()
    result["memory"] = measure.result() if measure else None
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["correctness", "reference", "timing", "memory"])
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--compute-type", default="float16")
    p.add_argument("--case", type=int, default=0)
    a = p.parse_args()
    inputs = json.loads((ROOT / "inputs.json").read_text())
    result = dict(arguments=vars(a), input_sha256=hashlib.sha256(
        (ROOT / "inputs.json").read_bytes()).hexdigest(),
        library_directory=os.environ.get("DYLD_LIBRARY_PATH"))
    try:
        if a.mode == "reference":
            result.update(reference(a, inputs))
        elif a.mode == "correctness":
            result.update(correctness(a, inputs))
        else:
            result.update(timing(a, inputs, a.mode == "memory"))
        usage = resource.getrusage(resource.RUSAGE_SELF)
        result["resource_usage"] = dict(minor_faults=usage.ru_minflt,
                                        major_faults=usage.ru_majflt,
                                        user_seconds=usage.ru_utime,
                                        system_seconds=usage.ru_stime)
        result["status"] = "completed"
    except Exception as e:
        result.update(status="failed", error=repr(e))
        save(a.output, result)
        raise
    save(a.output, result)


if __name__ == "__main__":
    main()
