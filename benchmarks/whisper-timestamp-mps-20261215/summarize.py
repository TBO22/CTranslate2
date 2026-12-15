"""Verify every token/score and summarize the matched timestamp benchmark."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import statistics


def summarize(folder):
    groups = defaultdict(lambda: defaultdict(list))
    references = {}
    counts = defaultdict(int)
    for path in sorted(folder.glob("[0-9]-*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["kind"] == "encode":
                continue
            key = tuple(row[k] for k in ("precision", "batch", "beam", "timestamps"))
            assert all(math.isfinite(score) for score in row["scores"]), path
            if key in references:
                assert row["tokens"] == references[key]["tokens"], (path, key, "tokens")
                assert row["scores"] == references[key]["scores"], (path, key, "scores")
            else:
                references[key] = row
            counts[row["label"]] += 1
            groups[(row["kind"],) + key][row["label"]].append(row)
    assert counts["baseline"] == counts["candidate"] == 64, counts
    results = []
    for key, variants in groups.items():
        result = dict(zip(("kind", "precision", "batch", "beam", "timestamps"), key))
        for label in ("baseline", "candidate"):
            warm = [r["seconds"] for r in variants[label] if not r["cold"]]
            cold = [r["seconds"] for r in variants[label] if r["cold"]]
            result[label] = {"warm_seconds": warm, "warm_median_seconds": statistics.median(warm),
                             "warm_range_seconds": [min(warm), max(warm)], "first_call_seconds": cold}
        base = result["baseline"]["warm_median_seconds"]
        candidate = result["candidate"]["warm_median_seconds"]
        result["latency_reduction_percent"] = 100 * (1 - candidate / base)
        result["speedup"] = base / candidate
        ref = references[key[1:]]
        result["returned_tokens_per_request"] = sum(map(len, ref["tokens"]))
        results.append(result)
    profiles = {}
    for path in sorted(folder.glob("[0-9]-*.log")):
        match = re.search(r"^CT2 MPS profile: (.+)$", path.read_text(), re.M)
        assert match, path
        profiles[path.stem] = {key: float(value) if "." in value else int(value)
                              for key, value in re.findall(r"(\w+)=([\d.]+)", match[1])}
    return {"exact_token_and_score_parity": True, "requests_checked": sum(counts.values()),
            "requests_per_variant": dict(counts), "results": results, "profiles": profiles}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    result = summarize(args.folder)
    (args.folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Verified exact tokens and scores for %d requests" % result["requests_checked"])
    for row in result["results"]:
        print("{kind} {precision} batch={batch} beam={beam} timestamps={timestamps}: "
              "{base:.6f} -> {candidate_seconds:.6f} s ({gain:+.2f}% latency reduction)".format(
                  **row, base=row["baseline"]["warm_median_seconds"],
                  candidate_seconds=row["candidate"]["warm_median_seconds"], gain=row["latency_reduction_percent"]))
