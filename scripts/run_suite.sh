#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHON_BIN="${PYTHON_BIN:-python}"
LIMIT="${MAX_SECONDS:-32400}"
"$PYTHON_BIN" -m tourism.cli run --catalog data/catalog_llm.json --reference-catalog data/catalog_lexical.json --config results/hpo/selected.json --out results/main --users 30 --max-seconds "$LIMIT"
