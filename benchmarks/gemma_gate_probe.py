"""Matched, uninstrumented Gemma CPU inference with recorded returned work."""
import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

MODEL = "unsloth/gemma-3-270m"
REVISION = "edcf1fe394ee1168e7c5538afd104cfb1f7947e6"
SQUAD_REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("inputs", "convert", "measure"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--source", default=MODEL)
    p.add_argument("--model", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--fixed", type=int, default=0)
    p.add_argument("--compute-type", default="int8_float32")
    a = p.parse_args()
    if a.phase in ("inputs", "convert"):
        import torch
        torch.set_num_threads(2)
    if a.phase == "inputs":
        from datasets import load_dataset
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(a.source, revision=REVISION)
        samples = load_dataset("rajpurkar/squad", split="validation",
                               revision=SQUAD_REVISION).shuffle(seed=42)[:a.limit]
        prompts = [f"Context: {c} Question: {q} Answer:"
                   for c, q in zip(samples["context"], samples["question"])]
        ids = [tokenizer.encode(x, truncation=True, max_length=512) for x in prompts]
        a.output.write_text(json.dumps({
            "model": MODEL, "revision": REVISION,
            "squad_revision": SQUAD_REVISION, "ids": ids,
            "tokens": [tokenizer.convert_ids_to_tokens(x) for x in ids]
        }) + "\n")
        return
    if a.phase == "convert":
        from ctranslate2.converters.transformers import TransformersConverter
        TransformersConverter(a.source, revision=REVISION).convert(
            str(a.output), force=True, quantization="float32")
        return

    import ctranslate2
    inputs = json.loads(a.inputs.read_text())["tokens"]
    if a.fixed and a.fixed < max(len(x)-1 for x in inputs):
        raise ValueError("Fixed length must retain every constrained prompt token")
    generator = ctranslate2.Generator(str(a.model), device="cpu",
                                    compute_type=a.compute_type,
                                    intra_threads=2, inter_threads=1)
    kwargs = dict(max_batch_size=8, sampling_topk=1, max_length=a.fixed or 512)
    if a.fixed:
        kwargs.update(min_length=a.fixed, end_token=[])
    generator.generate_batch(inputs[:min(8, max(1, len(inputs)//2))], **kwargs)
    before = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter()
    results = generator.generate_batch(inputs, **kwargs)
    elapsed = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_SELF)
    sequences = [x.sequences[0] for x in results]
    generated = []
    for prompt, sequence in zip(inputs, sequences):
        # The first token initializes the decoder and is not returned.
        prefix = prompt[1:]
        assert sequence[:len(prefix)] == prefix
        generated.append(len(sequence)-len(prefix))
    if a.fixed:
        assert [len(x) for x in sequences] == [a.fixed]*len(inputs)
    native = None
    if sys.platform == "darwin":
        import ctypes
        process = ctypes.CDLL(None)
        process._dyld_image_count.restype = ctypes.c_uint32
        process._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        process._dyld_get_image_name.restype = ctypes.c_char_p
        for i in range(process._dyld_image_count()):
            path = Path(process._dyld_get_image_name(i).decode())
            if path.name.startswith("libctranslate2."):
                native = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                break
    report = dict(
        platform=platform.platform(), module=ctranslate2.__file__, native=native,
        model_sha256=hashlib.sha256((a.model/"model.bin").read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(a.inputs.read_bytes()).hexdigest(),
        compute_type=generator.compute_type, fixed=a.fixed,
        prompt_lengths=[len(x) for x in inputs], generated_lengths=generated,
        returned_tokens=sum(map(len,sequences)), generated_tokens=sum(generated),
        seconds=elapsed, returned_tokens_per_s=sum(map(len,sequences))/elapsed,
        generated_tokens_per_s=sum(generated)/elapsed, sequences=sequences,
        user_s=after.ru_utime-before.ru_utime, system_s=after.ru_stime-before.ru_stime,
        minor_faults=after.ru_minflt-before.ru_minflt,
        major_faults=after.ru_majflt-before.ru_majflt)
    a.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!='sequences'}), flush=True)


if __name__ == "__main__":
    main()
