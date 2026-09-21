# Environment

`environment.yml` is the preferred reproducible environment. `requirements.txt` supports a pip-only installation. Abaqus is intentionally absent: its Python runtime and solver are proprietary and must be installed separately for `fe_validation/`.

The controlled V4 calculations were performed with NumPy/scikit-learn utilities and Abaqus/Standard 2024 for the separate representative FE campaign. Exact legacy package patch versions were not completely recoverable; the stored result fixtures protect manuscript values from silent drift.

