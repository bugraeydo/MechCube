"""Render manuscript regression fixtures as auditable Markdown tables."""

from __future__ import annotations

import json
from pathlib import Path


def markdown_table(title: str, mapping: dict) -> str:
    columns = sorted({key for values in mapping.values() for key in values})
    lines = [f"## {title}", "", "| Method | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    for method, values in mapping.items():
        lines.append("| " + method + " | " + " | ".join(str(values.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "results" / "summary" / "manuscript_regression_values.json"
    output = root / "results" / "summary" / "reproduced_tables.md"
    values = json.loads(source.read_text(encoding="utf-8"))
    sections = [
        markdown_table("Table 5: grouped benchmark", values["table_2_grouped"]),
        markdown_table("Table 7: OOD", values["table_5_ood_mae"]),
        markdown_table("Table 8: tail metrics", values["table_6_tail"]),
        markdown_table("Table 9: representation cost", values["table_7_cost"]),
    ]
    output.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

