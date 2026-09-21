"""Run the locked repeated nested-family low-data protocol."""

import sys
from pathlib import Path

CONTROLLED_DIR = Path(__file__).resolve().parent / "controlled"
sys.path.insert(0, str(CONTROLLED_DIR))

from run_repeated_low_data import main  # noqa: E402


if __name__ == "__main__":
    main()
