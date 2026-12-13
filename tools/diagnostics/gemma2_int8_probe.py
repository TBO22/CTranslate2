"""Record INT8 choices and FP32 logit gaps using the unchanged test fixtures."""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/tests"))
import ctranslate2
import test_gemma_conversion as tests


class Factory:
    def __init__(self, root):
        self.root = Path(root)
        self.index = 0

    def mktemp(self, name):
        self.index += 1
        path = self.root / (name + str(self.index))
        path.mkdir()
        return path


torch.set_num_threads(2)
records = []
with tempfile.TemporaryDirectory() as directory:
    factory = Factory(directory)
    cases = {
        "mqa": {"num_key_value_heads": 1},
        "gqa": {"num_key_value_heads": 2},
        "mha": {"num_key_value_heads": 4},
        "softcap-only": {"layer_types": ["full_attention", "full_attention"]},
        "window-only": {"attn_logit_softcapping": None, "attention_gain": 1},
    }
    for name, overrides in cases.items():
        options = dict(num_key_value_heads=2, attn_logit_softcapping=0.05,
                       attention_gain=4, sliding_window=4)
        options.update(overrides)
        _, model, _, tokens, path = tests._make_gemma_case(2, factory, **options)
        generator = ctranslate2.Generator(
            path, device="cpu", compute_type="int8_float32", intra_threads=2
        )
        assert generator.compute_type == "int8_float32"
        prompts = [[2] + [4 + (i * 7) % 60 for i in range(n - 1)]
                   for n in (3, 5, 13)]
        results = generator.generate_batch(
            [[tokens[i] for i in ids] for ids in prompts],
            max_length=1, min_length=1, sampling_topk=1,
            include_prompt_in_result=False, return_logits_vocab=True,
        )
        for prefix, result in zip(prompts, results):
            ids = result.sequences_ids[0]
            expected_ids, reference = tests._reference_greedy(model, prefix, 1)
            actual = tests._generation_logits(result, 1)
            non_eos = [i for i in range(len(tokens)) if i != 1]
            records.append({
                "case": name, "prompt_length": len(prefix),
                "actual_ids": ids, "reference_ids": expected_ids,
                "reference_gap": float(reference[0, non_eos].max() - reference[0, ids[0]]),
                "max_abs_logit_error": float(np.abs(actual[:, non_eos] - reference[:, non_eos]).max()),
                "greedy_from_actual_logits": actual.argmax(axis=-1).tolist(),
                "finite": bool(np.isfinite(actual[:, non_eos]).all()),
                "reference_logits": reference[:, non_eos].tolist(),
                "actual_logits": actual[:, non_eos].tolist(),
            })
Path(sys.argv[1]).write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
