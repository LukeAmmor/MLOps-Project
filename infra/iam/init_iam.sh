#!/bin/sh
# Create one RustFS user per pipeline step (and one for the MLflow server), each
# with exactly one policy from infra/iam/policies/<user>.json.
#
# Runs in the rustfs/rc image as the one-shot `iam-init` compose service, after
# bucket-init. Idempotent: rc overwrites existing policies and users, and
# re-attaching a policy does not duplicate it.
#
# Environment:
#   S3_ENDPOINT_URL, ROOT_ACCESS_KEY, ROOT_SECRET_KEY   admin connection
#   <USER>_SECRET_KEY   secret for each user, e.g. PIPELINE_DATA_SECRET_KEY
#                       for policies/pipeline-data.json
#
# Note: rc only takes keys as command-line arguments. They exist only inside
# this short-lived container and its throwaway alias file.
set -eu

rc alias set local "$S3_ENDPOINT_URL" "$ROOT_ACCESS_KEY" "$ROOT_SECRET_KEY" --quiet

for policy_file in /iam/policies/*.json; do
  user=$(basename "$policy_file" .json)
  secret_var=$(echo "$user" | tr 'a-z-' 'A-Z_')_SECRET_KEY
  eval "secret=\${$secret_var:-}"
  if [ -z "$secret" ]; then
    echo "ERROR: $secret_var is not set (needed for user $user)" >&2
    exit 1
  fi

  rc admin policy create local "$user" "$policy_file" --quiet
  rc admin user add local "$user" "$secret" --quiet
  rc admin policy attach local "$user" --user "$user" --quiet

  # Verify: the user must be enabled and carry exactly its own policy.
  info=$(rc admin user info local "$user" --json)
  policies=$(echo "$info" | tr -d ' \n' | sed -n 's/.*"policies":\[\([^]]*\)\].*/\1/p')
  status=$(echo "$info" | tr -d ' \n' | sed -n 's/.*"status":"\([a-z]*\)".*/\1/p')
  if [ "$policies" != "\"$user\"" ] || [ "$status" != "enabled" ]; then
    echo "ERROR: $user has status=$status policies=[$policies], expected enabled [\"$user\"]" >&2
    exit 1
  fi
  printf '%-20s policy=%-20s ok\n' "$user" "$user"
done
