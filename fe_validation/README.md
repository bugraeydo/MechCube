# FE validation

This directory contains the representative first-paper Abaqus validation only. It contains no Paper B polar or mixed-mode benchmark.

## Requirements

- Abaqus/Standard 2024 with CAE and `odbAccess` Python support.
- A valid local Abaqus license.
- Set `MECHCUBE_ABAQUS_COMMAND` if the command is not available as `abaqus`.

## Layout

- `abaqus/build_corrected_parametric_case.py`: six-stratum parametric model and input generator.
- `extraction/extract_odb_histories.py`: ODB mesh/history extraction.
- `configs/campaign_cases.csv`: frozen 18-case selection.
- `run_fixed_fe_campaign.py`: 18 cases x 3 meshes.
- `run_worst_case_fe.py`: three-mesh historical worst-case rerun.
- `analyze_fixed_fe_campaign.py`: contour and mesh-sensitivity summaries.
- `results/`: stored, lightweight final CSV/JSON evidence.

## Commands

PowerShell example:

```powershell
$env:MECHCUBE_ABAQUS_COMMAND = 'C:\SIMULIA\Commands\abaqus.bat'
python fe_validation/run_fixed_fe_campaign.py --workers 3
python fe_validation/analyze_fixed_fe_campaign.py
python fe_validation/run_worst_case_fe.py
```

Generated ODBs, INPs, logs, messages, and temporary solver files go under `fe_validation/work/` and are ignored by Git.

Abaqus is proprietary and is not distributed with MechCube. Normal CI does not invoke it.

