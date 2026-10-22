#!/usr/bin/env bash
# Least-privilege test suite for the pipeline steps. Run from the repository root
# with the stack up (docker compose ... up -d --wait):
#   tests/run_access_tests.sh
# 1. static check of the compose file (credentials and networks per step)
# 2. tests/test_access.py and tests/test_runtime.py inside every step container,
#    each with only that step's credentials
set -uo pipefail
cd "$(dirname "$0")/.."
COMPOSE=(docker compose --env-file .env -f infra/docker-compose.yml)

status=0
python3 tests/check_compose_isolation.py || status=1

"${COMPOSE[@]}" --profile pipeline build --quiet data
for step in data training qa registry release; do
  echo "== $step"
  if ! "${COMPOSE[@]}" run --rm --no-deps -T "$step" pytest -q -rN tests/test_access.py tests/test_runtime.py; then
    status=1
  fi
done

echo
[ "$status" -eq 0 ] && echo "ALL ACCESS TESTS PASSED" || echo "ACCESS TESTS FAILED"
exit "$status"
