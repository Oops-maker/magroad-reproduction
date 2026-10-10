#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
repro_root="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$repro_root/../Highcold-Benchmark/scripts/run_in_highcold_env.sh" --profile a100-cu121-py312-v1 -- python -u "$repro_root/reproduction/$1" "${@:2}"
