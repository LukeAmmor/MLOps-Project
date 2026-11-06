#!/usr/bin/env bash
# Unit tests: no network, no credentials. They run in the pipeline image (its locked
# packages) against this source tree, mounted read-only; the interface's page tests
# (tests/test_ui_*.py, Streamlit AppTest) run the same way in the ui image.
# Run from anywhere:
#   tests/run_unit_tests.sh [pytest arguments]   (with arguments, the ui image runs only
#                                                 the tests/test_ui_* files they name)
# MLOPS_ENV_FILE: the .env compose reads (default .env; the CI checkout uses ~/MLOps-Project/.env).
set -euo pipefail
cd "$(dirname "$0")/.."
COMPOSE=(docker compose --env-file "${MLOPS_ENV_FILE:-.env}" -f infra/docker-compose.yml --profile test)
"${COMPOSE[@]}" build --quiet unit-tests
"${COMPOSE[@]}" run --rm --no-deps -T -v "$PWD":/src:ro -w /src -e PYTHONPATH=/src -e PYTHONDONTWRITEBYTECODE=1 \
  unit-tests python -m pytest -q -p no:cacheprovider "$@"

if [ "$#" -eq 0 ]; then
  UI_TESTS=(tests/test_ui_*.py)
else
  UI_TESTS=()
  for arg in "$@"; do [[ "$arg" == tests/test_ui_* ]] && UI_TESTS+=("$arg"); done
fi
if [ "${#UI_TESTS[@]}" -gt 0 ]; then
  "${COMPOSE[@]}" --profile ui build --quiet approval-ui
  # Plain docker run: no credentials and no network (the service definition carries both).
  docker run --rm --network none -v "$PWD":/src:ro -w /src -e PYTHONPATH=/src -e PYTHONDONTWRITEBYTECODE=1 \
    mlops-approval-ui:local python -m pytest -q -p no:cacheprovider "${UI_TESTS[@]}"
fi
