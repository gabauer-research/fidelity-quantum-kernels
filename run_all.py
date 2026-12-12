"""Reproduce the exact ranks and all six numerical studies from the source tree."""

import os
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
STUDIES = (
    "analytical.four_qubit_rank",
    "experiments.reference_grid",
    "experiments.depth",
    "experiments.scaling",
    "experiments.input_geometry",
    "experiments.sample_size",
    "experiments.diagnostics",
)


def main():
    """Run each study in a fresh process using the current Python interpreter."""
    environment = dict(os.environ, MPLBACKEND="Agg")
    for step, module in enumerate(STUDIES, start=1):
        print(f"\n[{step}/{len(STUDIES)}] {module}", flush=True)
        subprocess.run(
            [sys.executable, "-m", module],
            cwd=PROJECT_ROOT,
            env=environment,
            check=True,
        )
    print(f"\nAll studies completed. Results saved in {PROJECT_ROOT / 'results'}")


if __name__ == "__main__":
    main()
