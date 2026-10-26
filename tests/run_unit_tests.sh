#!/usr/bin/env bash
# Unit tests: no network, no credentials. They run in the pipeline image (its locked
# packages) against this source tree, mounted read-only. Run from anywhere:
#   tests/run_unit_tests.sh [pytest arguments]
# MLOPS_ENV_FILE: the .env compose reads (default .env; the CI checkout uses ~/MLOps-Project/.env).
set -euo pipefail
cd "$(dirname "$0")/.."
COMPOSE=(docker compose --env-file "${MLOPS_ENV_FILE:-.env}" -f infra/docker-compose.yml --profile test)
"${COMPOSE[@]}" build --quiet unit-tests
"${COMPOSE[@]}" run --rm --no-deps -T -v "$PWD":/src:ro -w /src -e PYTHONPATH=/src -e PYTHONDONTWRITEBYTECODE=1 \
  unit-tests python -m pytest -q -p no:cacheprovider "$@"
