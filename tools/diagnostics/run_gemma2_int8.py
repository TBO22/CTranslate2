"""Run the original cases repeatedly on the same x86 host and wheel."""

import json
import os
import subprocess
import sys
from pathlib import Path


root = Path("results")
root.mkdir(exist_ok=True)
cpuinfo = Path("/proc/cpuinfo").read_text()
(root / "cpuinfo.txt").write_text(cpuinfo)
isas = ["AVX2"]
if "avx512f" in cpuinfo.split():
    isas.append("AVX512")
summary = []
for isa in isas:
    for backend, mkl in [("mkl", "1"), ("dnnl", "0")]:
        for repeat in range(5):
            label = f"{backend}-{isa}-{repeat}"
            env = dict(os.environ, CT2_USE_MKL=mkl, CT2_FORCE_CPU_ISA=isa,
                       CT2_VERBOSE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            with (root / (label + ".log")).open("w") as log:
                result = subprocess.run([
                    sys.executable, "-m", "pytest", "-q",
                    "python/tests/test_gemma_conversion.py",
                    "-k", "softcap_and_window_scores_and_cached_decode and cpu-int8_float32",
                    f"--junitxml={root / (label + '.xml')}",
                ], env=env, stdout=log, stderr=subprocess.STDOUT)
            probe = root / (label + ".json")
            with (root / (label + "-probe.log")).open("w") as log:
                subprocess.run([sys.executable, "tools/diagnostics/gemma2_int8_probe.py", str(probe)],
                               env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            data = json.loads(probe.read_text())
            summary.append({"label": label, "test_exit": result.returncode,
                            "max_reference_gap": max(x["reference_gap"] for x in data),
                            "max_abs_logit_error": max(x["max_abs_logit_error"] for x in data),
                            "records": data})
            print(label, "exit", result.returncode, "max gap", summary[-1]["max_reference_gap"],
                  "max logit error", summary[-1]["max_abs_logit_error"], flush=True)
            (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
