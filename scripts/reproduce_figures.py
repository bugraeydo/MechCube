"""Verify the four publication-figure artifacts shipped with the repository."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    folder = root / "figures" / "publication"
    report = {}
    for path in sorted(folder.glob("*.png")):
        report[path.name] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    output = folder / "figure_checksums.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

