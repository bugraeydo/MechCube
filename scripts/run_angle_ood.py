"""Run the controlled representation benchmark with the angle-OOD split."""

import sys
from pathlib import Path

CONTROLLED_DIR = Path(__file__).resolve().parent / "controlled"
sys.path.insert(0, str(CONTROLLED_DIR))

from run_four_method_compact_ridge import main  # noqa: E402


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    if "--split" not in sys.argv:
        sys.argv.extend(["--split", str(root / "data_external" / "splits" / "ood_angle_extrapolation.npz")])
    if "--output" not in sys.argv:
        sys.argv.extend(["--output", str(root / "results" / "generated" / "angle_ood.json")])
    main()
