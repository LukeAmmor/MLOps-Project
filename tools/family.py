"""Model families: which models can stand in for one another behind one address.

A client of a model sends some fields and reads some answers. Two models belong to the same
family when that contract is the same, so one can replace the other without the client noticing:

    target, task_type, classes     what comes back
    fields                         what goes in: each field's name and kind, sorted by name
    signature                      SHA-256 of those four

Saved with the candidate (metadata["family"], by the registry step), with one more list:

    accepts_empty                  the fields this model accepts empty

accepts_empty is not part of the signature, because it depends on the model and the plan: a random
forest handles empty values, a logistic regression without imputation does not, and the same
dataset retrained with either is still the same family. It is a rule on top: a new model must
accept empty every field the model it replaces accepted empty, otherwise a client that sends one
starts getting 422s. The known categories are left out for the same reason: they change with the
training data, and a value not seen in training is accepted anyway.

The dataset's SHA-256 is not the family either (it changes with every refresh of the data), and
neither is its name (two files can share one); the name only proposes what the family is called.
Standard library only: no dataset is read here, and the release step uses it too.
"""
import hashlib
import json
import re
from collections.abc import Iterable

MAX_NAME = 40
NAME_PATTERN = re.compile(rf"^[a-z0-9](?:[a-z0-9-]{{0,{MAX_NAME - 2}}}[a-z0-9])?$")
NUMBERED = 100   # a dataset name is not expected to need more than this many families


def identity(schema: dict) -> dict:
    """The family identity of a model, from the input schema saved with it."""
    kinds = {name: "numeric" for name in schema["numeric"]} | {name: "categorical" for name in schema["categorical"]}
    contract = {"target": schema["target"], "task_type": schema["task_type"], "classes": schema.get("classes"),
                "fields": [[name, kinds[name]] for name in sorted(schema["features"])]}
    text = json.dumps(contract, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return contract | {"signature": hashlib.sha256(text.encode()).hexdigest(), "accepts_empty": sorted(schema["nullable"])}


def of_metadata(metadata: dict) -> dict | None:
    """A candidate's family identity. A candidate registered before families existed has its schema
    and gets the same identity from it (its metadata is write-once); one with no schema has none."""
    if metadata.get("family"):
        return metadata["family"]
    return identity(metadata["schema"]) if metadata.get("schema") else None


def why_not_same(candidate: dict, serving: dict) -> str | None:
    """Why `candidate` cannot replace the model `serving` a family, in words; None when it can."""
    if candidate["signature"] == serving["signature"]:
        lost = sorted(set(serving["accepts_empty"]) - set(candidate["accepts_empty"]))
        if lost:
            return f"it refuses empty values the current model accepts: {', '.join(lost)}"
        return None
    for key, words in (("target", "target"), ("task_type", "task type"), ("classes", "classes")):
        if candidate[key] != serving[key]:
            return f"its {words} differs ({candidate[key]} against {serving[key]})"
    ours, theirs = dict(map(tuple, candidate["fields"])), dict(map(tuple, serving["fields"]))
    missing, extra = sorted(set(theirs) - set(ours)), sorted(set(ours) - set(theirs))
    kinds = sorted(name for name in set(ours) & set(theirs) if ours[name] != theirs[name])
    parts = [f"without {_some(missing)}" if missing else "", f"with {_some(extra)} added" if extra else "",
             f"{_some(kinds)} of another kind" if kinds else ""]
    return "its fields differ: " + ", ".join(p for p in parts if p)


def _some(names: list[str], shown: int = 3) -> str:
    return ", ".join(names[:shown]) + (f" and {len(names) - shown} more" if len(names) > shown else "")


def check_name(name: str) -> str:
    """A family name goes into object keys: refuse anything but lowercase letters, digits and hyphens."""
    if not isinstance(name, str) or not NAME_PATTERN.match(name):
        raise ValueError(f"invalid family name {name!r}: lowercase letters, digits and hyphens, at most {MAX_NAME}")
    return name


def proposed_name(dataset: str | None, taken: Iterable[str] = ()) -> str:
    """A family name from the dataset's file name, numbered when it is taken: breastcancer.csv gives
    breastcancer, then breastcancer-2."""
    stem = str(dataset or "").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:MAX_NAME - 4].strip("-") or "model"
    taken = set(taken)
    for name in [slug] + [f"{slug}-{n}" for n in range(2, NUMBERED)]:
        if name not in taken:
            return name
    raise ValueError(f"no free family name for {dataset!r}")


def dataset_name(metadata: dict) -> str | None:
    """The file name a candidate was trained on, as the registry recorded it."""
    dataset = metadata.get("dataset") or {}
    return (dataset.get("info") or {}).get("name") or dataset.get("name")
