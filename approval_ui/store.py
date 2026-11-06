"""What the interface reads and writes, with its own identity (approval-ui): the runs' state
from the mailbox (read), uploads and decision items to it (write-once). Nothing else: no data,
no model files, no reports, no MLflow, no cluster, no Docker (infra/iam/policies/approval-ui.json)."""
from tools import mailbox


def client():
    from tools.storage import s3_client

    return s3_client()


def index(s3) -> dict:
    return mailbox.read_index(s3)


def state(s3, run_id: str) -> dict | None:
    return mailbox.read_state(s3, run_id)


def upload(s3, data: bytes, name: str, by: str, is_test: bool) -> dict:
    return mailbox.put_upload(s3, data, name, by, is_test)


def send(s3, item: dict) -> str:
    return mailbox.put_item(s3, item)
