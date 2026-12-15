"""Compile the harness against two existing MPS builds, then run sequentially."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from summarize import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-source", "candidate-source", "base-build", "candidate-build", "model"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    features = output / "features.f32"
    np.load(folder / "features.npz")["features"].astype("<f4").tofile(features)
    assert hashlib.sha256(features.read_bytes()).hexdigest() == "ebc8d817b815f348aed3811055ef5ecb76b323afec2b7b0e8ed5ea88899610eb"
    builds = {"baseline": args.base_build.resolve(), "candidate": args.candidate_build.resolve()}
    sources = {"baseline": args.base_source.resolve(), "candidate": args.candidate_source.resolve()}
    metadata = {}
    for label in builds:
        source, build = sources[label], builds[label]
        command = ["clang++", "-std=c++17", "-O2", "-I" + str(source / "include"),
                   "-I" + str(source / "third_party"), str(folder / "benchmark.cc"),
                   "-L" + str(build), "-lctranslate2", "-Wl,-rpath," + str(build),
                   "-o", str(output / ("benchmark-" + label))]
        subprocess.run(command, check=True)
        metadata[label] = {
            "head": subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
            "dirty": bool(subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"])),
            "library_sha256": hashlib.sha256((build / "libctranslate2.dylib").read_bytes()).hexdigest(),
        }
    metadata["model_sha256"] = hashlib.sha256((args.model / "model.bin").read_bytes()).hexdigest()
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    jobs = []
    for mode in ("decode", "request"):
        for label in ("baseline", "candidate", "candidate", "baseline"):
            jobs.append((label, mode, "float16", 3 if mode == "decode" else 2))
    for label in builds:
        jobs.append((label, "decode", "float32", 1))
    for index, (label, mode, precision, samples) in enumerate(jobs):
        name = f"{index}-{label}-{mode}-{precision}"
        env = {k: v for k, v in os.environ.items() if not k.startswith("CT2_MPS_")}
        env["DYLD_LIBRARY_PATH"] = str(builds[label])
        env["CT2_MPS_PROFILE"] = "1"
        command = [str(output / ("benchmark-" + label)), label, str(args.model.resolve()),
                   str(features), precision, str(samples)]
        if mode == "request":
            command.append("full")
        with (output / (name + ".jsonl")).open("w") as out, (output / (name + ".log")).open("w") as err:
            subprocess.run(command, env=env, stdout=out, stderr=err, check=True)
        print(f"Completed {index + 1}/{len(jobs)}: {name}", flush=True)
    (output / "summary.json").write_text(json.dumps(summarize(output), indent=2) + "\n")


if __name__ == "__main__":
    main()
