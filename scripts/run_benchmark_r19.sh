#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
CONFIG="${THESIS_CONFIG:-$PWD/thesis_config_benchmark_r19_v3.yaml}"
export THESIS_CONFIG="$CONFIG"
PY="${PYTHON:-python3}"
SCRIPTS="$PWD/.github/skills/thesis-ollama-kg-rag/scripts"

usage() {
  printf '%s\n' \
    "Usage: bash scripts/run_benchmark_r19.sh MODE" \
    "  --verify  Check frozen inputs, complete answers/grades, and final reports (offline)" \
    "  --report  Verify and refresh statistics and cache-aware costs (offline)" \
    "  --run     Resume all stages; missing answers/grades incur API charges" \
    "  --grade   Resume test grading only, then refresh reports (may incur API charges)" \
    "  --test    Run offline regression tests" \
    "  --help    Show this help; also the default when no mode is supplied" \
    "Set PYTHON to your environment's Python executable; THESIS_CONFIG defaults to v3."
}

grade_benchmark() {
  # Initialize Transformers on the main thread before the grader starts workers.
  "$PY" -c '
import runpy
import sys
from pathlib import Path

script = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(script.parent))
sys.argv = sys.argv[1:]
from common import load_config, tokenizer
tokenizer(load_config())
runpy.run_path(str(script), run_name="__main__")
' "$SCRIPTS/20_evaluate_benchmark.py" "$@"
}

report_benchmark() {
  "$PY" "$SCRIPTS/22_stats_benchmark.py" --split test
  "$PY" "$SCRIPTS/23_cost_benchmark.py" --split dev --plan pilot
  "$PY" "$SCRIPTS/23_cost_benchmark.py" --split dev --plan dev-grid
  "$PY" "$SCRIPTS/23_cost_benchmark.py" --split test --plan test-main
}

if [ "$#" -gt 1 ]; then
  usage >&2
  exit 2
fi

case "${1:---help}" in
  --help)
    usage
    ;;
  --verify)
    "$PY" "$SCRIPTS/24_verify_benchmark.py"
    ;;
  --report)
    "$PY" "$SCRIPTS/24_verify_benchmark.py"
    report_benchmark
    ;;
  --run)
    : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"
    # Frozen corpus/index/KG assets must not be rebuilt in this work directory.
    "$PY" "$SCRIPTS/19_run_benchmark.py" --calibrate-threshold
    "$PY" "$SCRIPTS/19_run_benchmark.py" --plan pilot --limit 5
    grade_benchmark --split dev --plan pilot
    "$PY" "$SCRIPTS/19_run_benchmark.py" --plan dev-grid
    grade_benchmark --split dev --plan dev-grid
    "$PY" "$SCRIPTS/22_stats_benchmark.py" --split dev --dev-select
    "$PY" "$SCRIPTS/19_run_benchmark.py" --plan test-main
    grade_benchmark --split test
    report_benchmark
    ;;
  --grade)
    : "${OPENAI_API_KEY:?OPENAI_API_KEY is not set}"
    grade_benchmark --split test
    report_benchmark
    ;;
  --test)
    PYTHONPATH="$SCRIPTS${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m unittest \
      test_benchmark_protocol test_benchmark_cost test_openai_retry -v
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
