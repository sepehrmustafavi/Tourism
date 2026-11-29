#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHON_BIN="${PYTHON_BIN:-python}"
STAGE="${1:-verify}"
case "$STAGE" in
verify)
  "$PYTHON_BIN" -m unittest discover -s tests -v
  mkdir -p results
  VERIFY_DIR="$(mktemp -d results/verify.XXXXXX)"
  "$PYTHON_BIN" -m tourism.cli fixture --out "$VERIFY_DIR/fixture.json" --items 200
  "$PYTHON_BIN" -m tourism.cli run --catalog "$VERIFY_DIR/fixture.json" --config configs/smoke.json --out "$VERIFY_DIR/runs" --users 1 --seeds 11
  "$PYTHON_BIN" -m tourism.cli report --runs "$VERIFY_DIR/runs" --out "$VERIFY_DIR/report"
  ;;
pilot)
  "$PYTHON_BIN" -m tourism.cli fetch --out data/catalog_raw.json --revision 12a333da6c9036ac49444d9199cb690470b443ac
  "$PYTHON_BIN" scripts/model_selection.py sample
  "$PYTHON_BIN" -m tourism.cli extract --catalog data/model_pilot/sample.json --out data/model_pilot/small.json --backend llm --model Qwen/Qwen2.5-0.5B-Instruct
  "$PYTHON_BIN" -m tourism.cli extract --catalog data/model_pilot/sample.json --out data/model_pilot/reference.json --backend llm --model Qwen/Qwen2.5-3B-Instruct
  ;;
prepare)
  if [[ ! -f data/catalog_raw.json ]]; then
    "$PYTHON_BIN" -m tourism.cli fetch --out data/catalog_raw.json --revision 12a333da6c9036ac49444d9199cb690470b443ac
  fi
  "$PYTHON_BIN" -m tourism.cli extract --catalog data/catalog_raw.json --out data/catalog_llm.json --backend llm --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775
  "$PYTHON_BIN" -m tourism.cli extract --catalog data/catalog_raw.json --out data/catalog_lexical.json --backend lexical
  "$PYTHON_BIN" scripts/audit.py --catalog data/catalog_llm.json --out data/semantic_audit.csv --records 100
  ;;
tune)
  "$PYTHON_BIN" -m tourism.cli tune --catalog data/catalog_llm.json --reference-catalog data/catalog_lexical.json --config configs/main.json --out results/hpo --users 4
  "$PYTHON_BIN" scripts/estimate_runtime.py --catalog data/catalog_llm.json --reference-catalog data/catalog_lexical.json --config results/hpo/selected.json
  ;;
main) bash scripts/run_suite.sh ;;
lexical)
  "$PYTHON_BIN" -m tourism.cli run --catalog data/catalog_lexical.json --reference-catalog data/catalog_lexical.json --config results/hpo/selected.json --out results/lexical --methods full --max-seconds "${MAX_SECONDS:-32400}"
  "$PYTHON_BIN" scripts/backend_report.py --llm results/main --lexical results/lexical --out results/backend_comparison.json
  ;;
report)
  "$PYTHON_BIN" -m tourism.cli report --runs results/main --out results/report
  "$PYTHON_BIN" scripts/plot.py --summary results/report/summary.json --out results/figures
  ;;
backup)
  "$PYTHON_BIN" scripts/archive.py --source results --out tourism_results.zip
  "$PYTHON_BIN" scripts/archive.py --source data --out tourism_data.zip
  ;;
*) echo 'Usage: bash scripts/pipeline.sh {verify|pilot|prepare|tune|main|lexical|report|backup}' >&2; exit 2 ;;
esac
