#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-python}"

"${PYTHON_BIN}" experiments/avmo_experiments.py --preset smoke --out-dir Result/smoke_check
"${PYTHON_BIN}" experiments/run_guardrail_benchmark.py --runs 8 --max-batches 20 --batch-size 80 --out-dir Result/smoke_check
"${PYTHON_BIN}" experiments/run_avpp_guardrail_ablation.py --runs 8 --max-batches 20 --batch-size 80 --out-dir Result/smoke_check
"${PYTHON_BIN}" figures/make_guardrail_visual_summary.py

echo "Smoke check completed."
