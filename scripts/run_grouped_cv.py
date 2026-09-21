"""Run one controlled matched-Ridge fold/split (Raw/Tucker/HDMR/EMPR/PCA)."""

import sys
from pathlib import Path

CONTROLLED_DIR = Path(__file__).resolve().parent / "controlled"
sys.path.insert(0, str(CONTROLLED_DIR))

from run_four_method_compact_ridge import main  # noqa: E402


if __name__ == "__main__":
    main()
