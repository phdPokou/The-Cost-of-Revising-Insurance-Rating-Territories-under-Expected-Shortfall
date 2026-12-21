# The Cost of Revising Insurance Rating Territories under Expected Shortfall

[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25503148-1B365D?style=flat-square&logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.25503148)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-BA4028?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
![CUDA](https://img.shields.io/badge/CUDA-optional-487326?style=flat-square&logo=nvidia&logoColor=white)
[![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-2.2%2B-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.12%2B-34578B?style=flat-square&logo=scipy&logoColor=white)](https://scipy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.8%2B-3D6B5E?style=flat-square)](https://matplotlib.org/)
[![NetworkX](https://img.shields.io/badge/NetworkX-3.2%2B-7A4930?style=flat-square)](https://networkx.org/)
[![PyArrow](https://img.shields.io/badge/PyArrow-15%2B-444B5B?style=flat-square&logo=apachearrow&logoColor=white)](https://arrow.apache.org/)

**How much does an insurer gain from redrawing rating territories if it can already change premiums within each territory?** This repository compares those decisions on matched loss scenarios. It records both the initial tariff and subsequent boundary changes, so a better starting offer can be distinguished from the exercise of a revision right.

[Run the pipeline](#run-the-pipeline) · [Read the outputs](#read-the-outputs) · [Methods](METHODS.md) · [French instructions](README_RUN.md) · [Citation](#citation)

## Research design

| Component | Evidence | Interpretation |
|---|---|---|
| Administrative records | French GASPAR CatNat recognitions, municipal populations and boundaries | Recognition counts and spatial co-occurrence across 94 mainland departments, excluding Corsica |
| Finite trees | Enumerated decision rules and revision fees | Break-even calculations under the stated finite model |
| Underwriting simulation | Three periods of prices, retained exposure, claims and adjustment costs | Conditional comparisons of fitted procedures on common paths |
| Numerical checks | Search budgets, quantile resolution and paired resampling | Sensitivity to computation and simulation noise |

The administrative analysis uses 2010–2016 for fitting, 2017–2019 for development, 2020–2021 for validation and 2022–2024 for confirmation. Geography and population weights are held fixed retrospectively. Administrative recognitions do not measure insurance payouts. The simulated accounts use scenario units.

### Reading the main comparison

- **DIRECT-F** keeps territorial boundaries fixed while allowing repricing.
- **DIRECT-D** allows the search to revise boundaries after inception.
- **COMMON-ROOT** starts from the offer selected by DIRECT-F and searches over continuations.

In the reference run, DIRECT-D exceeded DIRECT-F by **0.548 basis points** of discounted reference premium on average. Neither selected procedure revised its map in any of the five fits. The entire contrast arose from different initial offers in fit 505. The common-start experiment addresses a different question because the best fixed-map continuation for that inherited offer is unknown.

## Run the pipeline

### 1. Prepare the inputs

Use the repository root or extract `IME_ZONING_PIPELINE.zip` and open PowerShell in the directory containing [run_ime_zoning.py](run_ime_zoning.py). Obtain `Data_IME.zip` from the [companion Zenodo record](https://doi.org/10.5281/zenodo.25503148) once published. The DOI is reserved for the replication package.

Extract the data separately. Set `$data` to the directory immediately above `raw`. Keep the geometry compressed and supply one GASPAR vintage.

| Required path relative to the data root | Purpose |
|---|---|
| `raw/api_geo_communes_population.json` | Population weights |
| `raw/communes-100m.geojson.gz` | Municipal polygons and adjacency |
| `raw/gaspar_extracted/catnat_gaspar_2026-08-19.csv` | Reference recognition records |

Keep [legacy/](legacy/) in the project for the historical audit. The data root needs write access for run-specific copies in `processed/` and `metadata/`.

### 2. Install and test

Use 64-bit Python 3.11 or later. These Windows PowerShell examples use Python 3.12. To use an existing Anaconda environment, assign its Python executable to `$py` instead of creating the virtual environment.

```powershell
$ErrorActionPreference = 'Stop'
$data = Join-Path $env:USERPROFILE 'Downloads\Data_IME'
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
$py = Join-Path $PWD '.venv\Scripts\python.exe'
& $py -m pip install -r .\requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Installation failed' }
& $py -m unittest discover -s .\tests -v
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
& $py -c "import torch; print('PyTorch', torch.__version__, 'CUDA available', torch.cuda.is_available())"
```

[requirements.txt](requirements.txt) specifies minimum versions. The stack also uses Shapely, pyproj and threadpoolctl. For GPU execution, select a compatible build using the [PyTorch installer](https://pytorch.org/get-started/locally/).

### 3. Run a diagnostic

```powershell
& $py .\run_ime_zoning.py --data-root $data --seed 42 --device auto --quick
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic failed' }
```

The diagnostic uses real inputs and one replication root with reduced budgets. Its results are unsuitable for reporting.

### 4. Run and verify the full experiment

```powershell
& $py .\run_ime_zoning.py --data-root $data --seed 42 --device auto
if ($LASTEXITCODE -ne 0) { throw 'Experiment failed' }
$run = Get-ChildItem -LiteralPath .\runs -Directory -Filter 'IME_*' |
    Sort-Object Name -Descending | Select-Object -First 1
& $py .\run_ime_zoning.py --verify $run.FullName
if ($LASTEXITCODE -ne 0) { throw 'Integrity check failed' }
$manifest = Get-Content -Raw -LiteralPath (Join-Path $run.FullName 'RESULTS_FREEZE.json') | ConvertFrom-Json
if ($manifest.diagnostic -ne $false) { throw 'Expected a full run' }
```

This example assumes one active run and the default output parent. For concurrent runs, use the exact directory printed by the intended run. The master seed is 42 and the full replication roots are 101, 202, 303, 404 and 505.

| Option | Behaviour |
|---|---|
| `--device auto` | Uses CUDA if PyTorch detects it, otherwise CPU |
| `--device cuda` | Requires CUDA, as in the reference experiment |
| `--device cpu` | Forces CPU execution |
| `--out-dir PATH` | Chooses the parent directory for new runs |
| `--resume PATH` | Restarts an incomplete run with its original options |
| `--verify PATH` | Checks the completed directory against its manifest |

## Read the outputs

Each execution creates a new `runs/IME_YYYYMMDD_HHMMSS/` directory. Keep completed directories unchanged. Adding files inside them can invalidate verification.

| Start here | What to inspect |
|---|---|
| `audit_inputs.csv` and `plan.json` | Input handling and run settings |
| `metrics/exact_cost_curve.csv` and `metrics/oracle_gaps.csv` | Fee thresholds and finite search losses |
| `metrics/ledger_summary.csv` and `metrics/coverage_summary.csv` | Underwriting accounts, coverage and actual revisions |
| `metrics/bootstrap_draws.csv` | Paired resampling conditional on fitted policies |
| `metadata/claim_evidence.csv` | Links between claims and computational evidence |
| `figures/` and `tables/` | Pipeline graphics and CSV/LaTeX tables |
| `logs/run.log` and `logs/env.json` | Progress, device and installed versions |
| `RESULTS_FREEZE.json` | File hashes, parameters and diagnostic flag |

The original run `IME_20261220_152605` used Windows 11, Python 3.14.6, PyTorch 2.12.0+cu126 and an NVIDIA GeForce RTX 3060 Laptop GPU. Different builds can change numerical rounding and file checksums. Verification checks the integrity of one run. A scientific comparison across machines also requires checking scores, selected offers and actual revisions.

## Citation

Use the creator list and version from the published Zenodo record when citing the software. The reserved identifier below refers to the code and data package.

**The Cost of Revising Insurance Rating Territories under Expected Shortfall: Replication Code and Data.** Zenodo. [10.5281/zenodo.25503148](https://doi.org/10.5281/zenodo.25503148)

## Data and software terms

Consult the release metadata and the original data providers’ notices for reuse conditions. The source archive reviewed for this README contains no standalone software licence.
