# DS317 Source Code

## Scope
Shared source code, configuration, reproducible notebooks, scripts, demo, and tests for the DS317 Group 4 project.

## Repository rules

- Run commands from the `DoAnFinal` root.
- Add `03_SourceCode` to `PYTHONPATH`, or run notebooks with the repository root as the working directory.
- Read data through `src.data.load_split(name)` once the locked split is available.
- Use `src.paths.ROOT`; do not add machine-specific absolute paths.
- Read seeds from `configs/seeds.yaml`; ordinary runs use 317 and stability runs use 2026–2030.
- Notebooks call functions in `src`; they must not duplicate pipeline logic.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r 03_SourceCode\requirements.txt
```

## Smoke test

```powershell
$env:PYTHONPATH = "03_SourceCode"
pytest 03_SourceCode\tests -q
```

The dataset loader, training scripts, and demo will be added only after their data/model contracts are approved and documented.
