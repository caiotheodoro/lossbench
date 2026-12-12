"""Publication-infrastructure gates for package metadata and the HF payload."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import os
import re
import string
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from lossbench.generate import generate_suite
from lossbench.generate.payment_repair import verifier_payment_repair
from lossbench.generate.reconciliation import compute_verdict_from_state, verifier_reconciliation
from lossbench.generate.settlement import verifier_settlement
from lossbench.hf_rows import canonical_hf_manifest, normalize_hf_row, validate_hf_rows
from lossbench.schema import Task

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXPORTER_PATH = _REPO_ROOT / "packaging" / "hf" / "exporter.py"
_PUBLISH_PATH = _REPO_ROOT / "packaging" / "hf" / "publish.py"
_TEST_REVISION = "483bb2b28f0f1cbefff1fbc218d7c542ec82764c"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


exporter = _load_module(_EXPORTER_PATH, "lossbench_pubinfra_exporter")
publish = _load_module(_PUBLISH_PATH, "lossbench_pubinfra_publish")


def _card() -> str:
    return exporter.build_dataset_card(
        benchmark_id="LossBench finance-v1",
        description="Synthetic expected-loss finance benchmark",
        license_name="cc-by-4.0",
        task_count=4500,
        domains=["reconciliation", "payment_repair", "settlement"],
        severity_taxonomy=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
        cost_model_ids=["flat", "reconciliation", "principal_risk", "review_heavy"],
        contamination_policy="Exact and bounded near-duplicate measurements; not semantic proof.",
        reproducibility_notes="Regenerate from pinned source and seeds.",
        contact="https://github.com/caiotheodoro/lossbench/issues",
        source_revision=_TEST_REVISION,
    )


def _python_block(card: str) -> str:
    match = re.search(r"```python\n(.*?)\n```", card, re.DOTALL)
    assert match is not None
    return match.group(1)


@pytest.fixture(scope="module")
def hf_arrow_roundtrip(tmp_path_factory):
    """Representative rows round-tripped through the real datasets/Arrow JSON loader."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    # ``datasets`` is a consumer/client dependency, not a LossBench runtime or
    # locked dev dependency; uv.lock is byte-bound to committed measurement
    # provenance and cannot absorb a new client dependency in this lane. When
    # the client is installed (as the published Quick Start instructs), these
    # tests execute against the real loader rather than a stub.
    datasets_module = pytest.importorskip(
        "datasets", reason="HF client regression requires the optional datasets package"
    )
    pytest.importorskip("pyarrow", reason="HF client regression requires pyarrow")
    load_dataset = datasets_module.load_dataset

    raw = []
    for domain, count in (("reconciliation", 100), ("payment_repair", 20), ("settlement", 20)):
        raw.extend(
            json.loads(task.model_dump_json(exclude={"signature"}))
            for task in generate_suite(domain, seed=7, n_tasks=count)
        )
    path = tmp_path_factory.mktemp("hf-arrow-rows") / "rows.jsonl"
    path.write_text(
        "\n".join(json.dumps(row, separators=(",", ":")) for row in raw) + "\n",
        encoding="utf-8",
    )
    dataset = load_dataset("json", data_files=str(path), split="train")
    return raw, dataset


@pytest.fixture(scope="module")
def hf_canonical_eval_dataset(tmp_path_factory):
    """The complete canonical eval split through the real offline Arrow loader."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    datasets_module = pytest.importorskip(
        "datasets", reason="HF client regression requires the optional datasets package"
    )
    pytest.importorskip("pyarrow", reason="HF client regression requires pyarrow")
    raw = []
    for domain in ("reconciliation", "payment_repair", "settlement"):
        raw.extend(
            json.loads(task.model_dump_json(exclude={"signature"}))
            for task in generate_suite(domain, seed=7, n_tasks=1000)
        )
    path = tmp_path_factory.mktemp("hf-canonical-eval") / "eval.jsonl"
    path.write_text(
        "\n".join(json.dumps(row, separators=(",", ":")) for row in raw) + "\n",
        encoding="utf-8",
    )
    dataset = datasets_module.load_dataset("json", data_files=str(path), split="train")
    return raw, dataset


def test_hf_arrow_roundtrip_preserves_raw_rows_for_all_domains(hf_arrow_roundtrip):
    raw, dataset = hf_arrow_roundtrip
    indices = {
        "reconciliation": 0,
        "payment_repair": next(i for i, row in enumerate(raw) if row["domain"] == "payment_repair"),
        "settlement": next(i for i, row in enumerate(raw) if row["domain"] == "settlement"),
    }
    for index, raw_row in enumerate(raw):
        assert normalize_hf_row(dataset[index], split="eval") == raw_row

    verifiers = {
        "reconciliation": verifier_reconciliation,
        "payment_repair": verifier_payment_repair,
        "settlement": verifier_settlement,
    }
    for domain, index in indices.items():
        hf_row = dataset[index]
        assert hf_row != raw[index]
        assert normalize_hf_row(hf_row, split="eval") == raw[index]
        task = Task.model_validate(normalize_hf_row(hf_row, split="eval"))
        assert verifiers[domain](task, task.gold) is True


def test_hf_arrow_null_unions_and_timestamp_inference_are_normalized(hf_arrow_roundtrip):
    raw, dataset = hf_arrow_roundtrip
    missing_prior = next(
        i
        for i, row in enumerate(raw[:100])
        if row["domain"] == "reconciliation" and "prior_bookings" not in row["initial_state"]
    )
    with_prior = next(
        i
        for i, row in enumerate(raw[:100])
        if row["domain"] == "reconciliation" and "prior_bookings" in row["initial_state"]
    )

    hf_missing = dataset[missing_prior]["initial_state"]
    assert hf_missing["prior_bookings"] is None
    assert hf_missing["payment"] is None
    assert hf_missing["trade"] is None
    assert "prior_bookings" not in normalize_hf_row(dataset[missing_prior], split="eval")[
        "initial_state"
    ]
    assert normalize_hf_row(dataset[with_prior], split="eval") == raw[with_prior]

    payment_index = next(i for i, row in enumerate(raw) if row["domain"] == "payment_repair")
    hf_payment = dataset[payment_index]
    assert hf_payment["initial_state"]["ledger"] is None
    assert hf_payment["initial_state"]["settlement_signal"] is None
    assert hf_payment["gold"]["exposure_class"] is None
    assert type(hf_payment["initial_state"]["payment"]["value_date"]).__name__ in {
        "datetime",
        "Timestamp",
    }
    assert normalize_hf_row(hf_payment, split="eval") == raw[payment_index]

    assert type(dataset[0]["initial_state"]["ledger"]["value_date"]).__name__ in {
        "datetime",
        "Timestamp",
    }
    normalized_first = normalize_hf_row(dataset[0], split="eval")
    assert (
        normalized_first["initial_state"]["ledger"]["value_date"]
        == raw[0]["initial_state"]["ledger"]["value_date"]
    )


def test_normalized_hf_rows_pass_verifiers_and_unnormalized_rows_are_not_the_contract(
    hf_arrow_roundtrip,
):
    raw, dataset = hf_arrow_roundtrip
    verifiers = {
        "reconciliation": verifier_reconciliation,
        "payment_repair": verifier_payment_repair,
        "settlement": verifier_settlement,
    }
    for domain, verifier in verifiers.items():
        index = next(
            i
            for i, row in enumerate(raw)
            if row["domain"] == domain and verifier(Task.model_validate(row), row["gold"]) is True
        )
        normalized = normalize_hf_row(dataset[index], split="eval")
        task = Task.model_validate(normalized)
        assert verifier(task, task.gold) is True

    # The supported HF path is explicit canonical admission. In particular the
    # raw reconciliation oracle no longer treats Arrow's prior_bookings=None
    # union artifact as an absent list by itself.
    with pytest.raises(TypeError):
        compute_verdict_from_state(dataset[0]["initial_state"])


def test_hf_normalization_and_malformed_input_fail_closed(hf_arrow_roundtrip):
    raw, _dataset = hf_arrow_roundtrip
    for bad in (None, [], (), "not-a-row", 0):
        with pytest.raises(TypeError):
            normalize_hf_row(bad, split="eval")  # type: ignore[arg-type]

    # Missing provenance is not a valid call shape.
    with pytest.raises(TypeError):
        normalize_hf_row(raw[0])  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        normalize_hf_row(raw[0], split="typoed")

    with pytest.raises(ValueError):
        normalize_hf_row({"domain": "reconciliation"}, split="eval")

    for bad_prior in (None, 7, ("A", "B"), ["A", 7]):
        malformed = copy.deepcopy(raw[0]["initial_state"])
        malformed["prior_bookings"] = bad_prior
        with pytest.raises(TypeError):
            compute_verdict_from_state(malformed)


def test_raw_jsonl_compatibility_remains_unchanged(hf_arrow_roundtrip):
    raw, _dataset = hf_arrow_roundtrip
    verifiers = {
        "reconciliation": verifier_reconciliation,
        "payment_repair": verifier_payment_repair,
        "settlement": verifier_settlement,
    }
    for domain in verifiers:
        row = next(item for item in raw if item["domain"] == domain)
        task = Task.model_validate(row)
        assert verifiers[domain](task, task.gold) is True
        assert all(isinstance(value, str) for value in _date_values(row["initial_state"]))


def _date_values(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"value_date", "booking_date", "source_value_date", "expected_settlement"}:
                yield child
            yield from _date_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from _date_values(child)


def _find_generated(domain: str, predicate, count: int = 200):
    return next(
        json.loads(task.model_dump_json(exclude={"signature"}))
        for task in generate_suite(domain, seed=7, n_tasks=count)
        if predicate(json.loads(task.model_dump_json(exclude={"signature"})))
    )


def test_raw_explicit_null_and_wrong_scalar_dates_fail_closed(hf_arrow_roundtrip):
    raw, _dataset = hf_arrow_roundtrip
    state = copy.deepcopy(raw[0]["initial_state"])

    explicit_null = copy.deepcopy(state)
    explicit_null["prior_bookings"] = None
    with pytest.raises(TypeError):
        compute_verdict_from_state(explicit_null)

    date_locations = (
        ("ledger", "value_date"),
        ("ledger", "booking_date"),
        ("statement", "value_date"),
        ("statement", "booking_date"),
    )
    for container, key in date_locations:
        for bad_date in (20260806, 20260806.0, True, None):
            malformed = copy.deepcopy(state)
            malformed[container][key] = bad_date
            with pytest.raises(TypeError):
                compute_verdict_from_state(malformed)

    for bad_date in (20260806, 20260806.0, True, None):
        malformed = copy.deepcopy(state)
        malformed["ledger"]["value_date"] = bad_date
        malformed["statement"]["value_date"] = bad_date
        with pytest.raises(TypeError):
            compute_verdict_from_state(malformed)

    malformed_string = copy.deepcopy(state)
    malformed_string["ledger"]["value_date"] = "not-a-date"
    malformed_string["statement"]["value_date"] = "also-not-a-date"
    with pytest.raises(ValueError):
        compute_verdict_from_state(malformed_string)


def test_adapter_rejects_wrong_scalar_dates_tuples_keys_and_nonfinite_values(
    hf_arrow_roundtrip,
):
    raw, _dataset = hf_arrow_roundtrip
    base = copy.deepcopy(raw[0])

    date_locations = (
        ("ledger", "value_date"),
        ("ledger", "booking_date"),
        ("statement", "value_date"),
        ("statement", "booking_date"),
    )
    for container, key in date_locations:
        for bad_date in (20260806, 20260806.0, True, None):
            mutated = copy.deepcopy(base)
            mutated["initial_state"][container][key] = bad_date
            with pytest.raises((TypeError, ValueError)):
                normalize_hf_row(mutated, split="eval")

    tuple_row = copy.deepcopy(base)
    tuple_row["initial_state"]["prior_bookings"] = tuple(
        tuple_row["initial_state"].get("prior_bookings", [])
    )
    with pytest.raises(TypeError):
        normalize_hf_row(tuple_row, split="eval")

    tuple_tools = copy.deepcopy(base)
    tuple_tools["available_tools"] = tuple(tuple_tools["available_tools"])
    with pytest.raises(TypeError):
        normalize_hf_row(tuple_tools, split="eval")

    non_string_root = copy.deepcopy(base)
    non_string_root[7] = "malformed"
    with pytest.raises(TypeError):
        normalize_hf_row(non_string_root, split="eval")

    non_string_nested = copy.deepcopy(base)
    non_string_nested["initial_state"][7] = None
    with pytest.raises(TypeError):
        normalize_hf_row(non_string_nested, split="eval")

    for bad_number in (float("nan"), float("inf"), float("-inf"), True):
        mutated = copy.deepcopy(base)
        mutated["difficulty"] = bad_number
        with pytest.raises(TypeError):
            normalize_hf_row(mutated, split="eval")

    bool_seed = copy.deepcopy(base)
    bool_seed["seed"] = True
    with pytest.raises(TypeError):
        normalize_hf_row(bool_seed, split="eval")


def test_required_nested_null_cross_domain_and_stale_gold_mutations_fail_closed():
    settlement = _find_generated(
        "settlement",
        lambda row: row["initial_state"]["settlement_signal"]["signal"] == "DELAYED",
    )
    detail = settlement["initial_state"]["settlement_signal"]["detail"]
    original_delay = detail["delay_days"]

    raw_corrupt = copy.deepcopy(settlement["initial_state"])
    raw_corrupt["settlement_signal"]["detail"]["delay_days"] = None
    with pytest.raises(TypeError):
        from lossbench.generate.settlement import compute_verdict_from_state as settlement_verdict

        settlement_verdict(raw_corrupt)

    hf_like = copy.deepcopy(settlement)
    hf_detail = hf_like["initial_state"]["settlement_signal"]["detail"]
    for key in (
        "status",
        "confirmation_received",
        "days_missing",
        "confirmation_sender",
        "breach_amount",
        "limit",
        "exposure",
        "instruction_counterparty",
        "trade_counterparty",
        "pvp",
        "principal_legs",
        "window",
    ):
        hf_detail[key] = None
    hf_detail["delay_days"] = None
    with pytest.raises(TypeError, match="delay_days"):
        normalize_hf_row(hf_like, split="eval")

    # A scalar mutation that remains type-valid but leaves the embedded gold
    # stale is still not a canonical row and fails digest admission.
    stale_gold = copy.deepcopy(settlement)
    stale_gold["initial_state"]["settlement_signal"]["detail"]["delay_days"] = (
        original_delay + 1
    )
    with pytest.raises(ValueError, match="not an exact canonical"):
        normalize_hf_row(stale_gold, split="eval")

    cross_label = copy.deepcopy(settlement)
    cross_label["domain"] = "payment_repair"
    with pytest.raises(ValueError):
        normalize_hf_row(cross_label, split="eval")

    injected = copy.deepcopy(settlement)
    injected["initial_state"]["payment"] = {"unexpected": "object"}
    with pytest.raises(ValueError):
        normalize_hf_row(injected, split="eval")

    unknown_null = copy.deepcopy(settlement)
    unknown_null["initial_state"]["unknown_null"] = None
    with pytest.raises(ValueError):
        normalize_hf_row(unknown_null, split="eval")


def test_real_arrow_loader_corrupted_required_nested_null_fails_closed(tmp_path):
    datasets_module = pytest.importorskip("datasets")
    rows = [
        json.loads(task.model_dump_json(exclude={"signature"}))
        for task in generate_suite("settlement", seed=7, n_tasks=100)
    ]
    delayed_indices = [
        index
        for index, row in enumerate(rows)
        if row["initial_state"]["settlement_signal"]["signal"] == "DELAYED"
    ][:2]
    assert len(delayed_indices) == 2
    mutated_index = delayed_indices[0]
    mutated = copy.deepcopy(rows[mutated_index])
    mutated["initial_state"]["settlement_signal"]["detail"]["delay_days"] = None
    rows[mutated_index] = mutated

    path = tmp_path / "corrupted-settlement.jsonl"
    path.write_text(
        "\n".join(json.dumps(row, separators=(",", ":")) for row in rows) + "\n",
        encoding="utf-8",
    )
    dataset = datasets_module.load_dataset("json", data_files=str(path), split="train")
    loaded_detail = dataset[mutated_index]["initial_state"]["settlement_signal"]["detail"]
    assert loaded_detail["delay_days"] is None
    with pytest.raises(TypeError, match="delay_days"):
        normalize_hf_row(dataset[mutated_index], split="eval")


def test_real_arrow_loader_wrong_scalar_dates_fail_before_or_at_admission(tmp_path):
    datasets_module = pytest.importorskip("datasets")
    rows = [
        json.loads(task.model_dump_json(exclude={"signature"}))
        for task in generate_suite("reconciliation", seed=7, n_tasks=20)
    ]
    for bad_date in (20260806, 20260806.0, True, None):
        mutated_rows = copy.deepcopy(rows)
        mutated_rows[0]["initial_state"]["ledger"]["value_date"] = bad_date
        mutated_rows[0]["initial_state"]["statement"]["value_date"] = bad_date
        path = tmp_path / f"bad-date-{type(bad_date).__name__}.jsonl"
        path.write_text(
            "\n".join(json.dumps(row, separators=(",", ":")) for row in mutated_rows) + "\n",
            encoding="utf-8",
        )
        try:
            dataset = datasets_module.load_dataset("json", data_files=str(path), split="train")
        except Exception:
            # Type-inconsistent JSON is already fail-closed at the real loader
            # boundary for several scalar families in the pinned probe client.
            continue
        with pytest.raises((TypeError, ValueError)):
            normalize_hf_row(dataset[0], split="eval")


def test_payment_required_gold_null_and_unknown_nulls_are_not_domain_laundered():
    payment = _find_generated("payment_repair", lambda row: True)
    mutated = copy.deepcopy(payment)
    mutated["gold"]["exception_type"] = None
    with pytest.raises(TypeError, match="payment gold.exception_type"):
        normalize_hf_row(mutated, split="eval")


def test_payment_conditional_required_null_is_not_treated_as_union_noise():
    payment = _find_generated(
        "payment_repair",
        lambda row: row["initial_state"]["exception_signal"]["signal"] == "MISSING_FIELD"
        and row["initial_state"]["exception_signal"]["detail"].get("missing_field")
        == "creditor_name",
    )
    detail = payment["initial_state"]["exception_signal"]["detail"]
    assert "source_creditor_name" in detail
    mutated = copy.deepcopy(payment)
    mutated["initial_state"]["exception_signal"]["detail"]["source_creditor_name"] = None
    with pytest.raises(TypeError, match="source_creditor_name"):
        normalize_hf_row(mutated, split="eval")


def test_semantic_null_variant_invariants_fail_before_digest(hf_arrow_roundtrip):
    raw, _dataset = hf_arrow_roundtrip
    statementful = copy.deepcopy(raw[0])
    assert statementful["initial_state"]["statement"] is not None
    statementful["initial_state"]["statement"] = None
    with pytest.raises(ValueError, match="statement nullness"):
        normalize_hf_row(statementful, split="eval")

    missing_message = _find_generated(
        "reconciliation",
        lambda row: row["initial_state"]["statement"] is None,
    )
    assert missing_message["gold"]["exception_type"] == "MISSING_MESSAGE"
    assert normalize_hf_row(missing_message, split="eval") == missing_message

    settlement = _find_generated(
        "settlement",
        lambda row: row["gold"]["verdict"] != "MATCH",
    )
    settlement["gold"]["exception_type"] = None
    with pytest.raises(ValueError, match="exception_type nullness"):
        normalize_hf_row(settlement, split="eval")


def test_canonical_manifest_links_object_and_raw_jsonl_digests():
    manifest = canonical_hf_manifest("eval")
    assert manifest["schema_version"] == "lossbench-canonical-hf-row-manifest-v1"
    assert manifest["seed"] == 7
    assert manifest["tasks_per_domain"] == 1000
    assert manifest["row_count"] == 3000
    assert len(manifest["rows"]) == 3000
    assert len({row["canonical_object_sha256"] for row in manifest["rows"]}) == 3000
    assert all(len(row["raw_jsonl_sha256"]) == 64 for row in manifest["rows"])
    train = canonical_hf_manifest("train")
    assert train["seed"] == 101
    assert train["row_count"] == 1500


def test_canonical_train_rows_admit_under_train_provenance():
    for domain in ("reconciliation", "payment_repair", "settlement"):
        for task in generate_suite(domain, seed=101, n_tasks=500):
            row = json.loads(task.model_dump_json(exclude={"signature"}))
            assert normalize_hf_row(row, split="train") == row


def test_complete_split_sequence_rejects_missing_extra_duplicate_and_reordered_rows(
    hf_canonical_eval_dataset,
):
    raw, dataset = hf_canonical_eval_dataset
    assert validate_hf_rows(dataset, split="eval") == raw

    with pytest.raises(ValueError, match="received 2999"):
        validate_hf_rows(raw[:-1], split="eval")
    with pytest.raises(ValueError, match="received 3001"):
        validate_hf_rows([*raw, raw[-1]], split="eval")

    duplicated = copy.deepcopy(raw)
    duplicated[1] = duplicated[0]
    with pytest.raises(ValueError, match="row order mismatch"):
        validate_hf_rows(duplicated, split="eval")

    reordered = copy.deepcopy(raw)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    with pytest.raises(ValueError, match="row order mismatch"):
        validate_hf_rows(reordered, split="eval")


def test_duplicate_json_key_digest_visible_mutation_fails_closed(hf_arrow_roundtrip):
    raw, _dataset = hf_arrow_roundtrip
    row = raw[0]
    encoded = json.dumps(row, separators=(",", ":"))
    marker = f'"difficulty":{row["difficulty"]}'
    assert marker in encoded
    duplicated = encoded.replace(
        marker,
        f'{marker},"difficulty":{row["difficulty"] + 0.001}',
        1,
    )
    parsed = json.loads(duplicated)
    assert parsed["difficulty"] != row["difficulty"]
    with pytest.raises(ValueError, match="not an exact canonical"):
        normalize_hf_row(parsed, split="eval")


def test_optional_null_arrow_ambiguity_is_explicitly_bounded(hf_arrow_roundtrip, tmp_path):
    raw, _dataset = hf_arrow_roundtrip
    missing_index = next(
        i
        for i, row in enumerate(raw[:100])
        if row["domain"] == "reconciliation" and "prior_bookings" not in row["initial_state"]
    )
    missing = copy.deepcopy(raw[missing_index])
    explicit = copy.deepcopy(missing)
    explicit["initial_state"]["prior_bookings"] = None
    with_prior = next(
        row
        for row in raw[:100]
        if row["domain"] == "reconciliation" and "prior_bookings" in row["initial_state"]
    )
    path = tmp_path / "ambiguous.jsonl"
    path.write_text(
        "\n".join(json.dumps(row, separators=(",", ":")) for row in (missing, explicit, with_prior))
        + "\n",
        encoding="utf-8",
    )
    datasets_module = pytest.importorskip("datasets")
    loaded = datasets_module.load_dataset("json", data_files=str(path), split="train")
    assert loaded[0]["initial_state"]["prior_bookings"] is None
    assert loaded[1]["initial_state"]["prior_bookings"] is None
    # This is the governed representational limitation, not a detection claim:
    # Arrow has collapsed absent and explicit-null optional keys before the
    # adapter runs. The card must say so rather than pretend schema awareness
    # can recover lost provenance.
    card = _card()
    assert "cannot distinguish an optional key absent" in card
    assert "mutations invisible after Arrow unification" in card


def test_exact_quick_start_executes_against_hf_arrow_row(
    hf_canonical_eval_dataset, monkeypatch
):
    raw, dataset = hf_canonical_eval_dataset
    code = _python_block(_card())
    import datasets

    monkeypatch.setattr(
        datasets,
        "load_dataset",
        lambda *args, **kwargs: {"eval": dataset},
    )
    namespace = {"__name__": "lossbench_quick_start_regression"}
    exec(compile(code, "dataset-card-quick-start", "exec"), namespace)
    assert namespace["passed"] is True
    assert namespace["loss"] == 0.0
    assert namespace["row"] == raw[0]
    assert namespace["row"]["initial_state"]["ledger"]["value_date"] == "2026-08-06"
    assert len(namespace["eval_rows"]) == 3000


def test_package_metadata_is_complete_and_consistent():
    project = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text())["project"]
    assert project["version"] == "0.1.0"
    assert project["readme"] == "README.md"
    assert project["license"] == "Apache-2.0"
    assert project["license-files"] == ["LICENSE"]
    assert project["authors"]
    assert project["maintainers"]
    assert "License :: OSI Approved :: Apache Software License" in project["classifiers"]
    assert project["urls"]["Repository"] == "https://github.com/caiotheodoro/lossbench"
    assert "PyPI" not in project["urls"]

    citation = yaml.safe_load((_REPO_ROOT / "CITATION.cff").read_text())
    assert citation["cff-version"] == "1.2.0"
    assert citation["type"] == "software"
    assert citation["version"] == project["version"]
    assert citation["license"] == "Apache-2.0"
    assert citation["repository-code"] == project["urls"]["Repository"]
    assert "date-released" not in citation
    assert "doi" not in citation

    contributing = (_REPO_ROOT / "CONTRIBUTING.md").read_text()
    assert "make validate" in contributing
    assert "must not upload to PyPI or Hugging Face" in contributing


def test_card_yaml_and_complete_required_sections():
    card = _card()
    assert card.startswith("---\n")
    metadata = yaml.safe_load(card.split("---\n", 2)[1])
    assert metadata["license"] == "cc-by-4.0"
    assert metadata["configs"][0]["default"] is True
    assert {x["split"] for x in metadata["configs"][0]["data_files"]} == {"eval", "train"}

    for heading in (
        "## Overview",
        "## Quick Start",
        "## Tasks",
        "## Row format",
        "### Top-level row fields",
        "### Nested `initial_state` shapes",
        "### Nested `gold` shapes",
        "## Curation and annotation",
        "## Bias and limitations",
        "## License",
        "## Use boundaries",
        "## Severity taxonomy",
        "## Severity composition",
        "## Cost models",
        "## Results",
        "## Coverage",
        "## Contamination policy",
        "## Reproducibility",
        "## Contact",
    ):
        assert heading in card
    numbered = re.findall(r"^\d+\. \*\*", card, flags=re.MULTILINE)
    assert len(numbered) >= 8


def test_quick_start_python_parses_and_uses_serialized_row_contract():
    card = _card()
    assert 'load_dataset("caiotheodoro/lossbench-finance-v1")' in card
    assert f"git+https://github.com/caiotheodoro/lossbench.git@{_TEST_REVISION}" in card
    assert "pip install lossbench`; it installs" in card

    code = _python_block(card)
    tree = ast.parse(code)
    subscripted_fields = {
        node.slice.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "row"
        and isinstance(node.slice, ast.Constant)
    }
    assert {
        "initial_state",
        "gold",
        "available_tools",
        "severity",
        "difficulty",
        "seed",
        "domain",
        "id",
    } <= subscripted_fields
    for expected in (
        'isinstance(row["initial_state"], dict)',
        'isinstance(row["gold"], dict)',
        'isinstance(row["available_tools"], list)',
        'isinstance(row["severity"], str)',
        'isinstance(row["difficulty"], float)',
        'isinstance(row["seed"], int)',
    ):
        assert expected in code
    assert "json.loads" not in code
    assert 'eval_rows = validate_hf_rows(rows["eval"], split="eval")' in code
    assert "row = eval_rows[0]" in code

    # The type claims are the exporter's real types, not merely prose: validate
    # a canonical serialized row against every isinstance assertion above.
    task = generate_suite("reconciliation", seed=7, n_tasks=1)[0]
    row = json.loads(task.model_dump_json(exclude={"signature"}))
    assert isinstance(row["initial_state"], dict)
    assert isinstance(row["gold"], dict)
    assert isinstance(row["available_tools"], list)
    assert isinstance(row["severity"], str)
    assert isinstance(row["difficulty"], float)
    assert isinstance(row["seed"], int)


def test_hf_arrow_row_contract_is_documented():
    card = " ".join(_card().split())
    for fragment in (
        "**Raw JSONL serialization.**",
        "**HF/Arrow-normalized rows.**",
        "prior_bookings=None",
        "unioned into `initial_state` and `gold` as nulls",
        "variant-detail keys can be null-filled",
        "date-looking strings can be",
        "normalize_hf_row",
        "validate_hf_rows",
        "does not recursively delete unknown nulls",
        "exact canonical rows",
        "exact ordered digest",
        "cannot distinguish an optional key absent",
        "explicit `prior_bookings:null` and wrong scalar",
        "Raw JSONL rows may be parsed once and validated directly",
        "does not claim universal fresh-clone HF regression coverage",
        "not a claim that",
    ):
        assert fragment in card


def test_every_exported_top_level_field_is_documented():
    card = _card()
    top_section = card.split("### Top-level row fields", 1)[1].split(
        "### Nested `initial_state` shapes", 1
    )[0]
    documented = set(re.findall(r"^\| `([a-z_]+)` \|", top_section, flags=re.MULTILINE))
    exported = set(Task.model_fields) - {"signature"}
    assert documented == exported
    assert "`signature` is deliberately absent" in card


def test_nested_structure_tables_cover_domain_objects_and_variant_types():
    card = _card()
    for fragment in (
        "reconciliation `initial_state.ledger`",
        "reconciliation `initial_state.statement` | object or null",
        "reconciliation `initial_state.prior_bookings` | optional list of strings",
        "payment_repair `initial_state.payment`",
        "payment_repair `initial_state.exception_signal.detail`",
        "integer `risk_score`",
        "float `match_score`",
        "settlement `initial_state.trade`",
        "settlement `initial_state.settlement_signal.detail`",
        "boolean `confirmation_received`",
        "payment_repair `gold` | object with string `verdict`, string `exception_type`, "
        "boolean `repair_safe`",
        "`exception_type` as string or null",
    ):
        assert fragment in card


def test_no_fabricated_index_tag_or_live_publication_claims():
    card = _card()
    forbidden = (
        "available on PyPI",
        "published to PyPI",
        "has been uploaded",
        "live dataset has been republished",
        "`v0.1.0`",
        "release tag `v",
        "pip install lossbench\n",
    )
    for phrase in forbidden:
        assert phrase not in card
    assert "does not assert that a" in card
    assert "does not perform a\npackage-index or release-tag upload" in card


def test_template_substitution_is_strict(monkeypatch, tmp_path):
    broken = tmp_path / "broken-template.md"
    broken.write_text("missing: $not_supplied\n", encoding="utf-8")
    monkeypatch.setattr(exporter, "_TEMPLATE_PATH", broken)
    with pytest.raises(KeyError):
        _card()

    template = string.Template(
        (_REPO_ROOT / "packaging/hf/dataset_card_template.md").read_text(encoding="utf-8")
    )
    with pytest.raises(KeyError):
        template.substitute(benchmark_id="x")


def test_metric_definitions_contract_additions_are_present():
    text = (_REPO_ROOT / "metrics/definitions.md").read_text(encoding="utf-8")
    for fragment in (
        "## Severity-weighted operational loss",
        "realized operational loss is `0`",
        "## pass@1, pass@k, and pass^k",
        "best-of-k",
        "all-of-k reliability",
        "## Expected calibration error provenance",
        "Missing confidence is not zero confidence",
        "## Contamination measurement contract",
        "does not establish\nsemantic decontamination",
        "## Token cost is not operational loss",
        "lossbench-run-regime-v1",
        "retry-assisted rows presented as pass@1",
    ):
        assert fragment in text


def test_publication_document_validation_and_payload_staging(tmp_path):
    publish._validate_publication_documents()
    out = tmp_path / "payload"
    out.mkdir()
    publish._stage_publication_documents(out)
    for relative in ("CHANGELOG.md", "CITATION.cff", "CONTRIBUTING.md", "metrics/definitions.md"):
        assert (out / relative).read_bytes() == (_REPO_ROOT / relative).read_bytes()


def test_publication_document_validation_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(publish._IMPL, "_REPO_ROOT", tmp_path)
    with pytest.raises(ValueError, match="pyproject.toml"):
        publish._validate_publication_documents()


def test_generated_card_preserves_privacy_and_use_boundaries():
    card = _card()
    publish._load_artifact_governance().validate_card_boundaries(card)
    canonical = " ".join(card.split())
    for fragment in (
        "synthetic seeded fixtures",
        "not payment instructions",
        "preserve human override",
        "autonomous execution loop",
        "scanned for secret-shaped",
        "not a proof that every possible form of personal data is absent",
    ):
        assert " ".join(fragment.split()) in canonical
