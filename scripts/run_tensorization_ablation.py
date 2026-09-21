"""Run the locked extraction-order reshape/permutation sensitivity analysis."""

import sys
from pathlib import Path

CONTROLLED_DIR = Path(__file__).resolve().parent / "controlled"
sys.path.insert(0, str(CONTROLLED_DIR))

from run_tensorization_shape_ablation import main  # noqa: E402


if __name__ == "__main__":
    main()
