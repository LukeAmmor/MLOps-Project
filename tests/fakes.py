"""Test doubles shared by the unit tests (no network): an in-memory S3 and a
synthetic table shaped like the canonical UCI table, with a learnable signal."""
import io

import numpy as np
import pandas as pd
from botocore.exceptions import ClientError

from experiments.prepare_datasets import CANONICAL_COLUMNS
from tools.data import SENSITIVE, TARGET


class MemoryS3:
    """In-memory versioned bucket store with the calls the storage helpers use."""

    def __init__(self, readable: bool = True):
        self.versions: dict[tuple[str, str], list[dict]] = {}
        self.readable = readable  # False = write-only identity (HeadObject denied)

    def head_object(self, Bucket, Key):
        if not self.readable:
            raise ClientError({"Error": {"Code": "403"}}, "HeadObject")
        if (Bucket, Key) not in self.versions:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        latest = self.versions[(Bucket, Key)][-1]
        return {"VersionId": latest["VersionId"], "Metadata": dict(latest["Metadata"])}

    def put_object(self, Bucket, Key, Body, Metadata, ContentType=None, IfNoneMatch=None):
        if IfNoneMatch == "*" and (Bucket, Key) in self.versions:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        history = self.versions.setdefault((Bucket, Key), [])
        history.append({"VersionId": str(len(history) + 1), "Body": Body, "Metadata": dict(Metadata),
                        "ContentType": ContentType})
        return {"VersionId": history[-1]["VersionId"]}

    def get_object(self, Bucket, Key, VersionId=None):
        if (Bucket, Key) not in self.versions:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        history = self.versions[(Bucket, Key)]
        v = next(v for v in history if v["VersionId"] == VersionId) if VersionId else history[-1]
        return {"Body": io.BytesIO(v["Body"]), "Metadata": dict(v["Metadata"]), "VersionId": v["VersionId"]}

    def keys(self, bucket: str) -> list[str]:
        return sorted(k for b, k in self.versions if b == bucket)

    def get_paginator(self, operation):
        assert operation == "list_objects_v2", operation
        store = self

        class Paginator:  # one page: enough for tests
            def paginate(self, Bucket, Prefix=""):
                yield {"Contents": [{"Key": k} for k in store.keys(Bucket) if k.startswith(Prefix)]}

        return Paginator()


def credit_table(n: int = 3000, seed: int = 0, male_share: float = 0.4) -> pd.DataFrame:
    """Canonical schema and codes; default risk rises with the most recent repayment
    delay (pay_1) and falls with the credit limit, as in the real data."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 100_000, n) for c in CANONICAL_COLUMNS})
    df["id"] = np.arange(1, n + 1)
    df["limit_bal"] = rng.integers(10_000, 800_000, n)
    df["age"] = rng.integers(21, 79, n)
    df["education"] = rng.integers(0, 7, n)
    df["marriage"] = rng.integers(0, 4, n)
    for i in range(1, 7):
        df[f"pay_{i}"] = rng.choice([-2, -1, 0, 1, 2, 3], n, p=[0.15, 0.2, 0.45, 0.1, 0.07, 0.03])
    df[SENSITIVE] = rng.choice([1, 2], n, p=[male_share, 1 - male_share])
    logit = -1.1 + 1.4 * df["pay_1"].clip(-1, 3) - 1.5e-6 * df["limit_bal"] + rng.normal(0, 0.5, n)
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df[CANONICAL_COLUMNS].astype("int64")


QA_RUN_ID = "agentic-20261030T120000Z-abc123"
PRODUCTION_RUN_ID = "classic-20261024T100000Z-aaaaaa"


def qa_evaluation(train_df: pd.DataFrame, gate: dict, run_id: str = QA_RUN_ID, production: bool = True):
    """(evaluation, QA gate result) for a candidate trained on `train_df`, computed by the QA
    stage's own code (pipeline_classic.steps.evaluate_candidate) in an in-memory store:
    synthetic holdout and reference tables and, if `production`, a production model
    trained on a clean table."""
    from pipeline_classic.steps import evaluate_candidate
    from tools import data, registry
    from tools.datasets import to_parquet_bytes
    from tools.storage import put_versioned
    from tools.training import dump_model, train

    s3 = MemoryS3()
    for name, df in (("canonical", credit_table(3000, seed=7)), ("holdout", credit_table(1200, seed=8))):
        put_versioned(s3, data.REFERENCE_BUCKET, data.REFERENCE_KEYS[name], to_parquet_bytes(df))
    processed = data.store_clean(s3, "upload-01", train_df.dropna().astype("int64"), "u" * 64)
    metadata = {"pipeline": "agentic", "author": "tester", "git_commit": "f" * 40,
                "dataset": {"id": "upload-01", "upload_sha256": "u" * 64, "processed": processed}}
    if production:
        clean = credit_table(2000, seed=3)
        registry.register_candidate(s3, run_id=PRODUCTION_RUN_ID, model_bytes=dump_model(train(clean)[0]),
                                    metadata=metadata)
        registry.record_gate_decision(s3, PRODUCTION_RUN_ID, gate_result={"stage": "qa", "passed": True},
                                      decision={"decision": "request_approval"}, holdout={}, reports=[])
        registry.record_approval(s3, PRODUCTION_RUN_ID, decision="approve", approver="A. Person", reason="first")
    model_bytes = dump_model(train(train_df.dropna().astype("int64"))[0])
    registry.register_candidate(s3, run_id=run_id, model_bytes=model_bytes, metadata=metadata)
    metadata, model = registry.load_candidate(s3, run_id)
    evaluation, gate_result, _, _ = evaluate_candidate(s3, gate, run_id, metadata, model)
    return evaluation, gate_result


def as_agentic_run(record: dict, *, concerns: list[tuple[str, str]], summary: str | None,
                   run_id: str = "agentic-20261030T230000Z-def456") -> dict:
    """A recorded classic run record reshaped as an agentic one, for the interface and
    message tests: its id, the agents' concerns [(stage, text)] and the QA agent's approval
    summary in the QA stage's outputs (same schema, tools/run_record.py)."""
    import copy

    out = copy.deepcopy(record) | {"run_id": run_id, "pipeline": "agentic"}
    out["started_at"] = "2026-10-30T23:00:00.000Z"
    out["concerns"] = [{"stage": stage, "concern": text, "raised_by": f"{stage}_agent", "at": out["started_at"]}
                       for stage, text in concerns]
    for stage in out["stages"]:
        if stage["stage"] == "qa":
            stage["outputs"]["agent"] = {"agent": "qa", "approval_summary": summary}
    return out
