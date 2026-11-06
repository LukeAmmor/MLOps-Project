#!/usr/bin/env bash
# Least-privilege test suite for the pipeline steps. Run from the repository root
# with the stack up (docker compose ... up -d --wait):
#   tests/run_access_tests.sh
# 1. static check of the compose file (credentials and networks per step)
# 2. probe objects created with setup credentials
# 3. tests/test_access.py and tests/test_runtime.py inside every step container
#    and the recorder, each with only its own credentials; tests/test_access_ui.py in
#    the approval interface's container, with its own
# 4. probe objects removed with all their versions, even if a test failed
set -uo pipefail
cd "$(dirname "$0")/.."
COMPOSE=(docker compose --env-file "${MLOPS_ENV_FILE:-.env}" -f infra/docker-compose.yml)  # MLOPS_ENV_FILE: the CI checkout uses ~/MLOps-Project/.env
PROBES=("${COMPOSE[@]}" run --rm --no-deps -T setup python -m tests.access_probes)

status=0
python3 tests/check_compose_isolation.py || status=1

"${COMPOSE[@]}" --profile pipeline build --quiet data release  # pipeline image (steps, setup, unit tests) and release image (+ kubectl)
"${COMPOSE[@]}" --profile ui build --quiet approval-ui  # ui image (+ Streamlit)

cleanup_probes() {
  echo "== probe cleanup"
  "${PROBES[@]}" cleanup || status=1
}
trap 'cleanup_probes; exit 1' INT TERM

echo "== probe setup"
"${PROBES[@]}" create || status=1

for step in data training qa registry release recorder relay; do
  echo "== $step"
  if ! "${COMPOSE[@]}" run --rm --no-deps -T "$step" pytest -q -rN tests/test_access.py tests/test_runtime.py; then
    status=1
  fi
done

echo "== approval-ui"
if ! "${COMPOSE[@]}" --profile ui run --rm --no-deps -T approval-ui pytest -q -rN tests/test_access_ui.py tests/test_runtime.py; then
  status=1
fi

cleanup_probes

echo
[ "$status" -eq 0 ] && echo "ALL ACCESS TESTS PASSED" || echo "ACCESS TESTS FAILED"
exit "$status"
