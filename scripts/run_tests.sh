#!/bin/bash
# Run the test suite of this codebase.
#
# Suites, in order:
#   1. the project's own unit tests          (tests/, excluding tests/vendor)
#   2. the vendored rectified-flow + DiT suite (tests/vendor)
#   3. the vendored data-pipeline suite      (data/tests, its own rootdir)
#   4. with --integration: the distributed (4-process FSDP) semantics
#      tests and the end-to-end entrypoint tests (they build a small
#      REAL training set first via tests/generate_integration_fixtures.py,
#      then run bash run_trainer.sh / bash run_inference.sh against it)
#
# Usage:
#   bash scripts/run_tests.sh [--fast] [--integration] [pytest args...]
#
#   --fast         drop the multi-minute pieces (the heavy vendored DiT
#                  training test); unit-level coverage only
#   --integration  additionally run the dist + integration tests
#                  (expect ~30-45 min on a 12-core CPU session)
#
# The virtualenv: the data/.venv symlink convention (a fresh clone
# creates it:  ln -s /path/to/venv data/.venv  - it is gitignored) or
# the BARRADIFF_VENV environment override.
#
# Thread pinning is handled by the per-suite conftest files (a PBS
# session exports OMP_NUM_THREADS=1, which the conftests override with
# the session's core allowance).

set -eu

cd "$(dirname "$BASH_SOURCE[0]")/.."

VENV=${BARRADIFF_VENV:-$(pwd)/data/.venv}
PY=$VENV/bin/python
if [ ! -x "$PY" ]; then
  echo "no virtualenv at '$VENV' - create the data/.venv symlink or set BARRADIFF_VENV" >&2
  exit 1
fi

FAST=0
INTEGRATION=0
PASSTHROUGH=()
while [ $# -gt 0 ]; do
  case "$1" in
    --fast) FAST=1 ;;
    --integration) INTEGRATION=1 ;;
    *) PASSTHROUGH+=("$1") ;;
  esac
  shift
done

RESULTS=()
OVERALL=0

run_suite() {
  local name="$1"; shift
  echo
  echo "============================================================"
  echo "== $name"
  echo "============================================================"
  if "$@"; then
    RESULTS+=("PASS  $name")
  else
    RESULTS+=("FAIL  $name")
    OVERALL=1
  fi
}

# 1. the project's own unit tests (the dist/integration-marked tests
#    spawn multi-process worlds or build real training sets and run on
#    their own below)
run_suite "own unit tests" \
  "$PY" -m pytest tests/ --ignore=tests/vendor \
  -m "not dist and not integration" -q ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}

# 2. the vendored rectified-flow + DiT suite
if [ "$FAST" -eq 0 ]; then
  run_suite "vendored RF/DiT suite (incl. the heavy training test)" \
    "$PY" -m pytest tests/vendor -q ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}
else
  run_suite "vendored RF/DiT suite (fast subset)" \
    "$PY" -m pytest tests/vendor -q \
    --ignore=tests/vendor/test_dit_training.py \
    ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}
fi

# 3. the vendored data-pipeline suite: its own rootdir (data/), where
#    the vendored pyproject pins pythonpath=["src"] so THIS checkout's
#    data/src wins over any stale site-packages path file.
#    CUDA is masked: the pipeline is CPU-oriented, but its VAE runner
#    auto-detects cuda when visible and then rejects the suite's CPU
#    tensors (device check) - the mask makes the suite deterministic
#    on GPU nodes (same result as the CPU sessions it was written for).
run_suite "vendored data-pipeline suite" \
  env CUDA_VISIBLE_DEVICES= bash -c "cd data && '$PY' -m pytest tests/ -q -p no:cacheprovider"

# 4. the distributed + end-to-end suites (opt-in: they are slow)
if [ "$INTEGRATION" -eq 1 ]; then
  # every dist-marked test in tests/ spawns multi-process worlds
  # (test_fsdp_training.py's FSDP semantics + the GPU-pinning and
  # activation-checkpointing worlds of the newer suites)
  run_suite "distributed (FSDP) semantics" \
    "$PY" -m pytest tests/ --ignore=tests/vendor -m dist -q \
    ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}
  run_suite "end-to-end entrypoints (real training set + shell scripts)" \
    "$PY" -m pytest tests/test_integration_trainer.py \
    tests/test_integration_inference.py -m integration -q \
    ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}
fi

echo
echo "======================= summary ======================="
for line in "${RESULTS[@]}"; do
  echo "$line"
done
exit "$OVERALL"
