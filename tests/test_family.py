"""Unit tests (no network) for model families (tools/family.py) and the production pointer of each
family (tools/registry.py)."""
import pytest

from tests.fakes import MemoryS3, candidate, schema_of, small_model_bytes
from tools import family, registry

RUN_A = "agentic-20261109T100000Z-aaaaaa"
RUN_B = "agentic-20261109T100001Z-bbbbbb"
RUN_OLD = "classic-20261024T162052Z-f2f41d"


def changed(**fields) -> dict:
    return family.identity(schema_of() | fields)


def test_identity_holds_the_contract_and_its_hash():
    identity = family.identity(schema_of())
    assert set(identity) == {"target", "task_type", "classes", "fields", "signature", "accepts_empty"}
    assert identity["fields"] == [["amount", "numeric"], ["city", "categorical"], ["visits", "numeric"]]
    assert len(identity["signature"]) == 64 and identity["accepts_empty"] == ["city", "visits"]


def test_the_order_of_the_fields_does_not_change_the_family():
    schema = schema_of()
    assert changed(features=list(reversed(schema["features"])))["signature"] == family.identity(schema)["signature"]


@pytest.mark.parametrize("fields", [{"categories": {"city": ["Rabat"]}}, {"nullable": []}])
def test_what_depends_on_the_training_or_the_model_is_not_in_the_signature(fields):
    assert changed(**fields)["signature"] == family.identity(schema_of())["signature"]


@pytest.mark.parametrize("fields", [
    {"target": "other"}, {"task_type": "multiclass"}, {"classes": ["a", "b"]},
    {"features": ["amount", "visits"], "categorical": []},
    {"numeric": ["amount"], "categorical": ["visits", "city"]},
])
def test_what_a_client_sends_or_reads_is_in_the_signature(fields):
    assert changed(**fields)["signature"] != family.identity(schema_of())["signature"]


def test_a_model_of_the_same_contract_can_replace():
    assert family.why_not_same(family.identity(schema_of()), family.identity(schema_of())) is None


def test_a_model_that_accepts_more_empty_values_can_replace():
    assert family.why_not_same(family.identity(schema_of()), changed(nullable=["visits"])) is None


def test_a_model_that_accepts_fewer_empty_values_cannot_replace():
    words = family.why_not_same(changed(nullable=["visits"]), family.identity(schema_of()))
    assert words == "it refuses empty values the current model accepts: city"


@pytest.mark.parametrize("fields, words", [
    ({"target": "other"}, "its target differs"),
    ({"task_type": "multiclass"}, "its task type differs"),
    ({"features": ["amount", "visits"], "categorical": []}, "without city"),
    ({"features": ["amount", "visits", "city", "age"], "numeric": ["amount", "visits", "age"]}, "with age added"),
    ({"numeric": ["amount"], "categorical": ["visits", "city"]}, "visits of another kind"),
])
def test_the_reason_says_what_differs(fields, words):
    assert words in family.why_not_same(changed(**fields), family.identity(schema_of()))


@pytest.mark.parametrize("dataset, taken, name", [
    ("breastcancer.csv", (), "breastcancer"), ("breastcancer.csv", ("breastcancer",), "breastcancer-2"),
    ("breastcancer.csv", ("breastcancer", "breastcancer-2"), "breastcancer-3"),
    ("Default of Credit Cards.CSV", (), "default-of-credit-cards"), ("uploads/a/My_Data.v2.csv", (), "my-data-v2"),
    ("___.csv", (), "model"), (None, (), "model"), ("x" * 90 + ".csv", (), "x" * 36),
])
def test_a_name_is_proposed_from_the_file_name(dataset, taken, name):
    assert family.proposed_name(dataset, taken) == name
    family.check_name(name)


@pytest.mark.parametrize("name", ["", "A", "a b", "a/b", "../x", "-a", "a-", "a" * 41, None, 3])
def test_a_name_goes_into_a_key_so_only_safe_ones_pass(name):
    with pytest.raises(ValueError):
        family.check_name(name)


def test_a_candidate_registered_before_families_gets_its_identity_from_the_schema():
    assert family.of_metadata({"schema": schema_of()}) == family.identity(schema_of())
    assert family.of_metadata({"schema": schema_of(), "family": {"signature": "s"}}) == {"signature": "s"}
    assert family.of_metadata({"dataset": {}}) is None


def test_the_file_name_is_read_from_what_the_registry_recorded():
    assert family.dataset_name({"dataset": {"info": {"name": "a.csv"}}}) == "a.csv"
    assert family.dataset_name({"dataset": {"name": "b.csv"}}) == "b.csv"
    assert family.dataset_name({"dataset": {"id": "upload-01"}}) is None


# --- one production pointer per family --------------------------------------------------------

def test_each_family_has_its_own_pointer():
    s3 = MemoryS3()
    candidate(s3, RUN_A, small_model_bytes(), family="churn")
    candidate(s3, RUN_B, small_model_bytes(), family="credit")
    assert registry.get_family_production(s3, "churn")["run_id"] == RUN_A
    assert registry.get_family_production(s3, "credit")["run_id"] == RUN_B
    assert registry.get_family_production(s3, "other") is None
    assert [p["family"] for p in registry.family_pointers(s3)] == ["churn", "credit"]


def test_the_pointer_says_which_family_and_what_came_before():
    s3 = MemoryS3()
    candidate(s3, RUN_A, small_model_bytes())
    candidate(s3, RUN_B, small_model_bytes())
    pointer = registry.get_family_production(s3, "churn")
    assert pointer["previous_run_id"] == RUN_A and pointer["identity"] == family.identity(schema_of())


def test_a_family_promotion_leaves_the_old_pointer_untouched():
    s3 = MemoryS3()
    candidate(s3, RUN_OLD, small_model_bytes(), generic=False)
    before = s3.get_object(Bucket=registry.BUCKET, Key=registry.PRODUCTION_KEY)["VersionId"]
    candidate(s3, RUN_A, small_model_bytes())
    assert s3.get_object(Bucket=registry.BUCKET, Key=registry.PRODUCTION_KEY)["VersionId"] == before
    assert registry.get_production(s3)["run_id"] == RUN_OLD


def test_a_model_with_a_schema_cannot_take_the_old_pointer():
    s3 = MemoryS3()
    candidate(s3, RUN_A, small_model_bytes(), decision=None)
    with pytest.raises(registry.RegistryError, match="through its promote step"):
        registry.record_approval(s3, RUN_A, decision="approve", approver="A", reason="r")
    assert registry.get_production(s3) is None and registry.family_pointers(s3) == []


def test_a_model_without_a_schema_still_goes_to_the_old_pointer():
    s3 = MemoryS3()
    candidate(s3, RUN_OLD, small_model_bytes(), generic=False)
    assert registry.get_production(s3)["run_id"] == RUN_OLD and registry.family_pointers(s3) == []


def test_a_bad_family_name_writes_nothing():
    s3 = MemoryS3()
    candidate(s3, RUN_A, small_model_bytes(), decision=None)
    with pytest.raises(ValueError):
        registry.record_approval(s3, RUN_A, decision="approve", approver="A", reason="r", family="../production")
    assert registry.family_pointers(s3) == []


def test_the_pointer_naming_a_run_is_found_in_either_place():
    s3 = MemoryS3()
    candidate(s3, RUN_OLD, small_model_bytes(), generic=False)
    candidate(s3, RUN_A, small_model_bytes())
    assert registry.production_pointer_of(s3, RUN_OLD)["run_id"] == RUN_OLD
    assert registry.production_pointer_of(s3, RUN_A)["family"] == "churn"
    assert registry.production_pointer_of(s3, RUN_B) is None
