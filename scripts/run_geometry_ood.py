"""Run one geometry-stratum holdout using the controlled representation code."""

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stratum", choices=("noholes_ec", "noholes_hc", "noholes_ic", "holes_ec", "holes_hc", "holes_ic"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable, str(Path(__file__).parent / "controlled" / "run_four_method_compact_ridge.py"),
        "--split", str(root / "data_external" / "splits" / "geometry_logo" / f"ood_geometry_{args.stratum}_seed42.npz"),
        "--output", str(root / "results" / "generated" / f"geometry_{args.stratum}.json"),
    ]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()

