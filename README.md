# Anonymous Experiment Artifact

This folder contains the experiment code, compact result files, and plotting
scripts used for the anonymous submission. It intentionally excludes raw public
dataset archives, local Python environments, caches, paper review notes, and
machine-specific paths.

## Contents

```text
experiments/                  Experiment runners and public-data preprocessors
figures/                      Matplotlib script and generated guardrail figure
Result/avmo/                  Synthetic, robustness, ablation, and table CSVs
Result/public/                Public-data-derived compact CSVs and results
data/README.md                Instructions for obtaining raw public datasets
requirements.txt              Minimal Python dependencies
run_smoke.sh                  Lightweight sanity-check command sequence
```

## Environment

Use Python 3.10 or newer. Install dependencies with:

```bash
python -m pip install -r requirements.txt
```

The scripts use only public Python packages and relative paths. No credentials,
private data, or platform-specific paths are required.

## Quick Sanity Check

From this artifact root, run:

```bash
bash run_smoke.sh
```

This runs a small synthetic smoke preset and regenerates the guardrail visual
summary from the included CSV files.

## Reproducing Main Result Files

The full paper numbers are already included under `Result/`. To rerun selected
experiments, use the following commands from this folder:

```bash
python experiments/avmo_experiments.py --preset smoke --out-dir Result/avmo
python experiments/run_mo_peeking_benchmark.py --runs 300 --out-dir Result/avmo
python experiments/run_guardrail_benchmark.py --runs 300 --out-dir Result/avmo
python experiments/run_avpp_guardrail_ablation.py --runs 300 --out-dir Result/avmo
python experiments/run_avpp_full_pareto_ablation.py --runs 120 --out-dir Result/avmo
python experiments/run_near_boundary_benchmark.py --runs 80 --out-dir Result/avmo
python experiments/run_nonstationarity_sweep.py --runs 120 --out-dir Result/avmo
python experiments/run_public_guardrail_benchmark.py --runs 160 --out-dir Result/public
python figures/make_guardrail_visual_summary.py
```

The `full` presets may take substantially longer than the smoke checks. The
included CSV files are the cached full-run outputs used to generate the paper
tables and figure.

## Public Dataset Preprocessing

Raw public datasets are not redistributed in this artifact. After downloading
the datasets from their official sources, the preprocessors can convert local
copies into compact arm-objective CSVs:

```bash
python experiments/public_preprocessors.py --dataset kuairec \
  --input /path/to/KuaiRec/big_matrix.csv --out-dir Result/public/kuairec

python experiments/public_preprocessors.py --dataset letor \
  --input /path/to/LETOR/OHSUMED/Data/Fold1/testset.txt \
  --out-dir Result/public/letor_ohsumed

python experiments/public_preprocessors.py --dataset mslr \
  --input /path/to/MSLR-WEB30K/Fold1/test.txt --out-dir Result/public/mslr
```

The paper uses the included compact public-data-derived files rather than raw
user logs.

## Result-to-Paper Mapping

- Optional-stopping calibration: `Result/avmo/aa_calibration_full.csv`,
  `Result/avmo/mo_peeking_benchmark.csv`.
- Guardrail launch benchmark: `Result/avmo/guardrail_benchmark.csv`.
- Component ablation: `Result/avmo/avpp_guardrail_ablation.csv`.
- Public recommendation/ranking guardrail benchmark:
  `Result/public/public_guardrail_benchmark.csv`.
- Full-Pareto capability and limits:
  `Result/avmo/avpp_full_pareto_main.csv`,
  `Result/avmo/avpp_full_pareto_near.csv`.
- Robustness and scalability summaries:
  `Result/avmo/nongaussian_full.csv`,
  `Result/avmo/nonstationarity_sweep.csv`,
  `Result/avmo/scalability_full.csv`,
  `Result/avmo/mde_sensitivity_full.csv`,
  `Result/avmo/large_front_full.csv`.

## Anonymity

The artifact is prepared for anonymous review. It contains no author names,
institution names, local absolute paths, credentials, remote server addresses,
or review-process metadata. The word "anonymous" appears only in this README to
describe the review status of the artifact.
