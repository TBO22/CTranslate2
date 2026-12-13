"""Compare original and candidate checks with full fixture ordering and defaults."""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


root = Path("results")
root.mkdir(exist_ok=True)
(root / "cpuinfo.txt").write_text(Path("/proc/cpuinfo").read_text())
test = Path("python/tests/test_gemma_conversion.py")
candidate = test.read_bytes()
original = subprocess.check_output([
    "git", "show", "54de12f9925c5efb18fbea63bbd2c0b8e5a3ede7:" + str(test)
])
summary = []
failed = False
try:
    for backend, mkl in [("default", None), ("mkl", "1"), ("dnnl", "0")]:
        for stage, contents in [("original", original), ("candidate", candidate)]:
            test.write_bytes(contents)
            for repeat in range(3):
                label = f"{backend}-{stage}-{repeat}"
                env = dict(os.environ, CT2_VERBOSE="1")
                for name in ("CT2_FORCE_CPU_ISA", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "CT2_USE_MKL"):
                    env.pop(name, None)
                if mkl is not None:
                    env["CT2_USE_MKL"] = mkl
                report = root / (label + ".xml")
                with (root / (label + ".log")).open("w") as log:
                    result = subprocess.run([
                        sys.executable, "-m", "pytest", "-q", str(test), f"--junitxml={report}",
                    ], env=env, stdout=log, stderr=subprocess.STDOUT)
                cases = list(ET.parse(report).getroot().iter("testcase"))
                failures = [t.attrib for t in cases if t.find("failure") is not None or t.find("error") is not None]
                summary.append({"label": label, "test_exit": result.returncode, "failures": failures})
                failed |= stage == "candidate" and result.returncode != 0
                print(label, "exit", result.returncode, "failures", len(failures), flush=True)
                (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
finally:
    test.write_bytes(candidate)
sys.exit(failed)
