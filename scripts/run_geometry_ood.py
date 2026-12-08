"""Run one geometry-stratum holdout using the controlled representation code."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from mechcube.utils.dataset_paths import resolve_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stratum", choices=("noholes_ec", "noholes_hc", "noholes_ic", "holes_ec", "holes_hc", "holes_ic"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data_root = Path(os.environ.get("MECHCUBE_DATA_ROOT", root / "data_external"))
    split = resolve_split(root, data_root, f"geometry_logo/ood_geometry_{args.stratum}_seed42.npz")
    command = [
        sys.executable, str(Path(__file__).parent / "controlled" / "run_four_method_compact_ridge.py"),
        "--split", str(split),
        "--output", str(root / "results" / "generated" / f"geometry_{args.stratum}.json"),
    ]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()

