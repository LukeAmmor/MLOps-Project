"""Create the per-step MLflow users and the experiment grants they need.

Runs as the one-shot `mlflow-init` service once the MLflow server is healthy,
authenticated as the admin user (MLFLOW_TRACKING_USERNAME / _PASSWORD).
Idempotent: existing users get their password re-synced from .env, existing
grants are reset to the configured permission.

No access without a grant (default_permission = NO_PERMISSIONS in
infra/mlflow/basic_auth.ini): reading and writing are granted per experiment here.
Steps without MLflow credentials (data, qa, release) get no user at all. The recorder
gets one to log audit records (tools/audit.py), with write access to pipeline-audit only.
"""
import os
import sys

from mlflow.exceptions import RestException
from mlflow.server.auth.client import AuthServiceClient
from mlflow.tracking import MlflowClient

USERS = {
    "training": "TRAINING_MLFLOW_PASSWORD",
    "registry": "REGISTRY_MLFLOW_PASSWORD",
    "recorder": "RECORDER_MLFLOW_PASSWORD",
}
# experiment name -> {user: permission}
EXPERIMENT_GRANTS = {
    # Target of tests/test_access.py: training may write, registry may only read.
    "access-tests": {"training": "EDIT", "registry": "READ"},
    # Training runs of the old pipelines (kept for their history); the registry's register
    # task reads them.
    "credit-default": {"training": "EDIT", "registry": "READ"},
    # Training runs of the graph's train step (pipeline/steps.py); the registry step
    # downloads the model from them.
    "agentic-pipeline": {"training": "EDIT", "registry": "READ"},
    # One MLflow run per pipeline run holding its audit records (tools/audit.py).
    "pipeline-audit": {"recorder": "EDIT"},
}


def error_code(e: RestException) -> str:
    return getattr(e, "error_code", "") or ""


def main() -> int:
    uri = os.environ["MLFLOW_TRACKING_URI"]
    auth = AuthServiceClient(uri)
    client = MlflowClient(uri)

    for username, password_var in USERS.items():
        password = os.environ[password_var]
        try:
            auth.get_user(username)
            auth.update_user_password(username, password)
            print(f"user {username:<10} exists, password synced")
        except RestException as e:
            if error_code(e) != "RESOURCE_DOES_NOT_EXIST":
                raise
            auth.create_user(username, password)
            print(f"user {username:<10} created")

    for name, grants in EXPERIMENT_GRANTS.items():
        experiment = client.get_experiment_by_name(name)
        experiment_id = experiment.experiment_id if experiment else client.create_experiment(name)
        for username, permission in grants.items():
            try:
                auth.grant_user_permission(username, "experiment", experiment_id, permission)
            except RestException as e:
                if error_code(e) != "RESOURCE_ALREADY_EXISTS":
                    raise
                auth.revoke_user_permission(username, "experiment", experiment_id)
                auth.grant_user_permission(username, "experiment", experiment_id, permission)
            print(f"experiment {name!r} (id {experiment_id}): {username} -> {permission}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
