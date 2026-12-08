# Contributing

This repository is currently private. Changes should be made on a branch and must preserve the scientific protocol unless the change is explicitly identified as a new experiment.

Before proposing a change:

1. run the maintained CI lint scope: `ruff check src tests scripts/reproduce_tables.py scripts/reproduce_figures.py scripts/validate_manifest.py`;
2. run `pytest`;
3. run `python scripts/reproduce_tables.py`;
4. confirm `tests/test_result_regression.py` still passes;
5. document any data or numerical change in `CHANGELOG.md` and provenance notes.

Do not commit credentials, personal paths, large arrays, ODBs, checkpoints, unrelated research evidence, or result replacements. A numerical change to a published fixture requires an evidence-backed scientific review, not merely a test update.

