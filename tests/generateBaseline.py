"""Regenerate reference outputs in tests/reference (run only for intended changes)."""
import datetime
import json
import os
import platform
import subprocess
import sys

import numpy as np
import scipy

# Make regressionCases importable when run with F5 or from the shell
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regressionCases import cases, repoRoot, runCase  # noqa: E402

referenceDir = os.path.join(repoRoot, "tests", "reference")


def main() -> None:
    """Run every regression case and write one JSON reference file per case."""
    # Record code and library versions
    gitCommit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repoRoot,
                               capture_output=True, text=True).stdout.strip()
    meta = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "gitCommit": gitCommit,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }

    # Run cases and save references
    os.makedirs(referenceDir, exist_ok=True)
    for caseName, case in cases.items():
        result = runCase(case)
        with open(os.path.join(referenceDir, caseName + ".json"), "w") as file:
            json.dump({"case": case, "meta": meta, **result}, file, indent=1)

        # Print summary
        scalars = result["scalars"]
        print(f"{caseName:12s} Itot={scalars['perfo.Itot']:8.2f} Ns  tb={scalars['perfo.tb']:6.3f} s  "
              f"PcMax={scalars['perfo.PcMax']:6.2f} bar")


if __name__ == "__main__":
    main()
