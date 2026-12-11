"""Exact-wheel T5Gemma release-gate comparison; no runtime patches or timing hooks."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import statistics
import subprocess
import time

MODEL = "jordimas/t5gemma-2-270m-270m"
REVISION = "dfb6d0d619d8e6d42f279a6197abb90dec0137c1"
SQUAD = "7b6d24c440a36b6815f21b70d25016731768db1f"


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(args):
    import ctranslate2
    from datasets import load_dataset
    from transformers import AutoTokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = load_dataset("rajpurkar/squad", split="validation", revision=SQUAD)
    samples = samples.shuffle(seed=42)[:args.limit]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    ids = [tokenizer.encode(f"Context: {c} Question: {q} Answer:",
                            truncation=True, max_length=512)
           for c, q in zip(samples["context"], samples["question"])]
    inputs = [tokenizer.convert_ids_to_tokens(row) for row in ids]
    (out / "inputs.json").write_text(json.dumps(inputs) + "\n")
    ctranslate2.converters.TransformersConverter(MODEL, revision=REVISION).convert(
        str(out / "model"), force=True, quantization="float32")
    manifest = dict(model=MODEL, revision=REVISION, squad_revision=SQUAD,
                    model_sha256=digest(out / "model/model.bin"),
                    inputs_sha256=digest(out / "inputs.json"),
                    prompt_lengths=list(map(len, ids)), version=ctranslate2.__version__)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def worker(args):
    import ctranslate2

    inputs = json.loads(Path(args.inputs).read_text())
    translator = ctranslate2.Translator(args.model, device="cpu",
                                         compute_type="int8_float32", intra_threads=2)
    options = dict(beam_size=2, sampling_topk=1, max_batch_size=8, max_decoding_length=64)
    if args.mode == "fixed":
        options.update(min_decoding_length=64, end_token=[])
    translator.translate_batch(inputs[:8], **options)
    before = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter()
    results = translator.translate_batch(inputs, **options)
    elapsed = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_SELF)
    hypotheses = [row.hypotheses[0] for row in results]
    lengths = list(map(len, hypotheses))
    if not lengths or not all(lengths):
        raise ValueError("Empty completions")
    if args.mode == "fixed" and lengths != [64] * len(inputs):
        raise ValueError(f"Fixed-length contract violated: {lengths}")
    library_root = Path(ctranslate2.__file__).resolve().parent.parent
    native = list(library_root.glob("ctranslate2.libs/libctranslate2*.so*"))
    if len(native) != 1:
        raise ValueError(f"Cannot identify native library: {native}")
    record = dict(version=ctranslate2.__version__, compute_type=translator.compute_type,
                  mode=args.mode, elapsed_seconds=elapsed, tokens=sum(lengths),
                  tokens_per_sec=sum(lengths) / elapsed, lengths=lengths,
                  hypotheses=hypotheses,
                  native_sha256=digest(native[0]),
                  native_dependencies=subprocess.check_output(["ldd", native[0]], text=True),
                  output_sha256=hashlib.sha256(json.dumps(hypotheses).encode()).hexdigest(),
                  minor_faults=after.ru_minflt - before.ru_minflt,
                  major_faults=after.ru_majflt - before.ru_majflt,
                  user_seconds=after.ru_utime - before.ru_utime,
                  system_seconds=after.ru_stime - before.ru_stime,
                  involuntary_switches=after.ru_nivcsw - before.ru_nivcsw)
    print(json.dumps(record))


def compare(args):
    out = Path(args.out).resolve()
    records = []
    # The last comparison uses the candidate wheel under BOTH labels.
    for control in (False, True):
        for mode in (("natural",) if control else ("natural", "fixed")):
            for repeat in range(args.repeats):
                labels = ["baseline", "candidate"]
                if repeat % 2:
                    labels.reverse()
                for label in labels:
                    python = args.candidate if control or label == "candidate" else args.baseline
                    command = [python, str(Path(__file__).resolve()), "worker",
                               "--model", str(out / "base/model"),
                               "--inputs", str(out / "base/inputs.json"), "--mode", mode]
                    name = f"{'control' if control else 'comparison'}-{mode}-{repeat}-{label}"
                    with (out / f"{name}.log").open("w") as log:
                        raw = subprocess.check_output(command, stderr=log, text=True)
                    record = dict(json.loads(raw.strip().splitlines()[-1]),
                                  label=label, repeat=repeat, control=control)
                    records.append(record)
                    with (out / "measurements.jsonl").open("a") as stream:
                        stream.write(json.dumps(record) + "\n")
                    print(name, record["tokens"], f'{record["tokens_per_sec"]:.3f} tokens/s', flush=True)
    summary = []
    for control, mode in ((False, "natural"), (False, "fixed"), (True, "natural")):
        chosen = [r for r in records if r["control"] == control and r["mode"] == mode]
        rates = {label: statistics.median(r["tokens_per_sec"] for r in chosen if r["label"] == label)
                 for label in ("baseline", "candidate")}
        summary.append(dict(control=control, mode=mode, medians=rates,
                            percent_change=100 * (rates["candidate"] / rates["baseline"] - 1),
                            all_outputs_equal=len({r["output_sha256"] for r in chosen}) == 1,
                            all_work_equal=len({tuple(r["lengths"]) for r in chosen}) == 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--out", required=True)
    prep.add_argument("--limit", type=int, default=50)
    work = sub.add_parser("worker")
    work.add_argument("--model", required=True)
    work.add_argument("--inputs", required=True)
    work.add_argument("--mode", choices=("natural", "fixed"), required=True)
    comp = sub.add_parser("compare")
    comp.add_argument("--out", required=True)
    comp.add_argument("--baseline", required=True)
    comp.add_argument("--candidate", required=True)
    comp.add_argument("--repeats", type=int, default=3)
    arguments = parser.parse_args()
    {"prepare": prepare, "worker": worker, "compare": compare}[arguments.command](arguments)
