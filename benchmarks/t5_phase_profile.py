"""Fixed-work phase/operator counters and a same-wheel glibc allocator control."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def library(python):
    code = ("import ctranslate2,pathlib; root=pathlib.Path(ctranslate2.__file__).resolve().parent.parent;"
            "libs=list(root.glob('ctranslate2.libs/libctranslate2*.so*'));"
            "assert len(libs)==1,libs; print(libs[0])")
    return subprocess.check_output([python, "-c", code], text=True).strip()


def symbols(path):
    raw = subprocess.check_output(["nm", "-D", "--defined-only", path], text=True)
    names = [line.split()[-1] for line in raw.splitlines() if len(line.split()) >= 3]
    displays = subprocess.check_output(["c++filt"], input="\n".join(names), text=True).splitlines()
    prefixes = dict(
        ENCODER_SYMBOL="ctranslate2::layers::TransformerEncoder::operator()(std::vector<",
        DECODER_SYMBOL="ctranslate2::layers::TransformerDecoder::decode(",
        DENSE_SYMBOL="ctranslate2::layers::Dense::operator()(",
        MATMUL_SYMBOL="ctranslate2::ops::MatMul::operator()(",
        SOFTMAX_SYMBOL="ctranslate2::ops::SoftMax::operator()(ctranslate2::StorageView const&, ctranslate2::StorageView const*,",
        CONCAT_SYMBOL="ctranslate2::ops::Concat::operator()(",
        TILE_SYMBOL="ctranslate2::ops::Tile::operator()(ctranslate2::StorageView const&,")
    result = {}
    for key, prefix in prefixes.items():
        matches = [name for name, display in zip(names, displays) if display.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"Expected one {key}, got {matches}")
        result[key] = matches[0]
    return result


def main(args):
    out = Path(args.out).resolve()
    here = Path(__file__).resolve().parent
    libs = {label: library(python) for label, python in (("baseline", args.baseline), ("candidate", args.candidate))}
    names = {label: symbols(lib) for label, lib in libs.items()}
    if names["baseline"] != names["candidate"]:
        raise ValueError("Phase-hook ABI differs between these exact wheels")
    (out / "symbols.h").write_text("".join(f'#define {key} "{name}"\n' for key, name in names["candidate"].items()))
    hook = out / "timing_hooks.so"
    subprocess.check_call(["g++", "-O2", "-std=c++17", "-fPIC", "-shared", "-I", str(out),
                           "-I", str(Path(args.headers).resolve() / "include"),
                           str(here / "t5_phase_hooks.cc"), "-ldl", "-o", str(hook)])
    exported = subprocess.check_output(["nm", "-D", "--defined-only", str(hook)], text=True)
    assert all(name in exported for name in names["candidate"].values())
    records = []
    for label in ("baseline", "candidate", "candidate-heap-reuse"):
        runtime = "baseline" if label == "baseline" else "candidate"
        python = args.baseline if runtime == "baseline" else args.candidate
        env = dict(os.environ, LD_PRELOAD=str(hook), CT2_DIAG_LIBRARY=libs[runtime], CT2_DIAG_OPERATORS="1")
        env.pop("MALLOC_MMAP_THRESHOLD_", None)
        env.pop("MALLOC_TRIM_THRESHOLD_", None)
        if label == "candidate-heap-reuse":
            env.update(MALLOC_MMAP_THRESHOLD_="268435456", MALLOC_TRIM_THRESHOLD_="268435456")
        command = [python, str(here / "t5_phase_worker.py"), "--model", str(out / "base/model"),
                   "--inputs", str(out / "base/inputs.json"), "--compute-type", "int8_float32",
                   "--timers", str(hook), "--operators", "--gate-warmup", "--length", "64"]
        protocol = '\n'.join(json.dumps(r) for r in [dict(mode="fixed", repeat=-1), dict(mode="fixed", repeat=0), dict(stop=True)]) + '\n'
        print("Starting", label, flush=True)
        with (out / f"profile-{label}.log").open("w") as log:
            raw = subprocess.check_output(command, env=env, input=protocol, text=True, stderr=log)
        (out / f"profile-{label}-raw.jsonl").write_text(raw)
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        assert rows[0]["ready"]
        row = dict(rows[-1], label=label)
        assert row["max_step_plus_one"] == 64
        records.append(row)
        (out / "profiles.json").write_text(json.dumps(records, indent=2) + "\n")
        print(label, row["tokens_per_second"], "tokens/s", row["resource_usage"], flush=True)
    assert len({r["output_sha256"] for r in records}) == 1
    assert len({(r["encoder_calls"], r["decoder_calls"], r["decoder_row_steps"]) for r in records}) == 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--headers", required=True)
    main(p.parse_args())
