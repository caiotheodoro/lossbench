"""Redistribution governance: privacy scan and explicit use-boundary contract."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_GOVERNANCE_PATH = _REPO_ROOT / "packaging" / "hf" / "artifact_governance.py"
_PUBLISH_PATH = _REPO_ROOT / "packaging" / "hf" / "publish.py"
_FIXTURES = _REPO_ROOT / "tests" / "fixtures" / "artifact_governance"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


governance = _load_module(_GOVERNANCE_PATH, "lossbench_hf_artifact_governance_test")
publish = _load_module(_PUBLISH_PATH, "lossbench_hf_publish_for_governance_test")


def _scan_one_file(tmp_path: Path, name: str, content: str):
    root = tmp_path / "scan-root"
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(content, encoding="utf-8")
    return governance.scan_payload_tree(root)


def test_benign_synthetic_benchmark_row_fixture_is_clean(tmp_path):
    content = (_FIXTURES / "benign_task.jsonl").read_text(encoding="utf-8")
    assert _scan_one_file(tmp_path, "data.jsonl", content) == []


def test_negative_control_fixture_covers_secret_and_pii_shapes(tmp_path):
    cases = json.loads((_FIXTURES / "negative_control_injections.json").read_text())
    assert len(cases) >= 7
    for case in cases:
        injected = case["prefix"] + case["value"] + case["suffix"]
        case_root = tmp_path / case["name"].replace(" ", "-")
        findings = _scan_one_file(case_root, "payload.txt", injected)
        rules = {finding.rule for finding in findings}
        assert case["expected_rule"] in rules, case["name"]
        assert case["value"] not in governance.format_findings(findings)


@pytest.mark.parametrize(
    ("content", "expected_rule"),
    [
        ("authorization: https://user:pass@example.invalid/path", "url_embedded_credential"),
        ("aws key AKIAABCDEFGHIJKLMNOP", "aws_access_key_id"),
        ("AWS_SECRET_ACCESS_KEY=negative-control-value", "secret_assignment"),
        ("authorization bearer negativecontroltoken000000000000", "bearer_token"),
        ("iban GB29 NWBK 6016 1331 9268 19", "iban"),
        ("home 123 Synthetic Hill Street", "street_address"),
        ("temporary copy /home/alice/payload.jsonl", "home_directory_path"),
    ],
)
def test_scanner_additional_negative_controls(tmp_path, content, expected_rule):
    findings = _scan_one_file(tmp_path, "payload.txt", content)
    assert expected_rule in {finding.rule for finding in findings}


def test_secret_assignment_placeholders_are_not_an_exception_path(tmp_path):
    findings = _scan_one_file(tmp_path, "notes.txt", "api_key = example\n")
    assert "secret_assignment" in {finding.rule for finding in findings}


@pytest.mark.parametrize(
    ("content", "expected_rule"),
    [
        ('{"first\\u005fname": "Synthetic Person"}', "personal_data_key"),
        ('{"note": "person\\u0040example.com"}', "email_address"),
    ],
)
def test_jsonl_unicode_escape_negative_controls(tmp_path, content, expected_rule):
    findings = _scan_one_file(tmp_path, "data.jsonl", content + "\n")
    assert expected_rule in {finding.rule for finding in findings}


def test_finance_entity_rows_enforce_reviewed_synthetic_fixture_shape(tmp_path):
    content = (
        '{"payment":{"creditor_name":"Alice Smith"}}\n'
        '{"payment":{"creditor_name":"ACME INDUSTRIES GMBH"}}\n'
    )
    findings = _scan_one_file(tmp_path, "data.jsonl", content)
    by_line = {(finding.line, finding.rule) for finding in findings}
    assert (1, "unreviewed_entity_name") in by_line
    assert not any(line == 2 and rule == "unreviewed_entity_name" for line, rule in by_line)


def test_invalid_jsonl_is_not_a_verifiable_redistribution_artifact(tmp_path):
    findings = _scan_one_file(tmp_path, "data.jsonl", '{"unterminated": \n')
    assert "invalid_jsonl" in {finding.rule for finding in findings}
    findings = _scan_one_file(tmp_path, "rows.jsonl", '["not", "an", "object"]\n')
    assert "jsonl_row_not_object" in {finding.rule for finding in findings}


def test_scanner_covers_redistributed_filenames(tmp_path):
    findings = _scan_one_file(tmp_path, "person@example.com.jsonl", "{}\n")
    assert "email_address" in {finding.rule for finding in findings}


def test_scanner_cli_exit_codes_do_not_leak_matched_bytes(tmp_path, capsys):
    root = tmp_path / "payload"
    root.mkdir()
    payload = root / "payload.txt"
    payload.write_text("synthetic fixture\n", encoding="utf-8")
    assert governance.main([str(root)]) == 0
    payload.write_text("contact person@example.com\n", encoding="utf-8")
    assert governance.main([str(root)]) == 1
    output = capsys.readouterr().out
    assert "pii/email_address" in output
    assert "person@example.com" not in output


def test_scanner_rejects_unscannable_or_linking_artifacts(tmp_path):
    root = tmp_path / "payload"
    root.mkdir()
    (root / "binary.bin").write_bytes(b"\x00\x01\x02")
    (root / "link.txt").symlink_to(root / "binary.bin")
    findings = governance.scan_payload_tree(root)
    rules = {finding.rule for finding in findings}
    assert "binary_file_unscanned" in rules
    assert "symlink_forbidden" in rules


def _valid_manifest_contract() -> dict:
    split_provenance = {"sha256": "0" * 64, "tasks": 1, "seed": 7}
    return {
        "schema_version": governance.MANIFEST_SCHEMA_VERSION,
        "scanner": {
            "status": "pass",
            "version": governance.SCANNER_VERSION,
            "scope": governance.SCAN_SCOPE,
            "reviewed_exceptions": 0,
            "exception_path": governance.EXCEPTION_PATH,
            "jsonl": {
                "parse_required": True,
                "unicode_escape_decode_scan": True,
                "finance_entity_fixture_contract": True,
            },
        },
        "license": {
            "dataset": "cc-by-4.0",
            "dataset_url": "https://creativecommons.org/licenses/by/4.0/",
            "source_code": "Apache-2.0",
            "source_code_url": "https://www.apache.org/licenses/LICENSE-2.0",
            "attribution": "LossBench contributors",
            "source_repository": "https://github.com/caiotheodoro/lossbench",
        },
        "provenance": {
            "benchmark_rows": {
                "synthetic": True,
                "generator": "lossbench.generate.generate_suite",
                "eval": dict(split_provenance),
                "train": dict(split_provenance),
            },
            "result_artifacts": {"present": False, "run_id": None, "sha256": {}},
        },
        "boundaries": {
            "human_override_required": True,
            "autonomous_money_movement_permitted": False,
            "benchmark_rows_are_payment_instructions": False,
            "production_ready": False,
            "provenance_statement": governance.PROVENANCE_STATEMENT,
            "human_override_statement": governance.HUMAN_OVERRIDE_STATEMENT,
            "no_autonomous_money_movement_statement": governance.NO_AUTONOMOUS_MONEY_STATEMENT,
            "privacy_statement": governance.PRIVACY_STATEMENT,
        },
    }


def test_card_boundary_validation_rejects_missing_money_movement_boundary():
    card = "\n".join(
        fragment
        for fragment in governance.CARD_REQUIRED_FRAGMENTS
        if fragment != "autonomous execution loop"
    )
    with pytest.raises(ValueError, match="autonomous execution loop"):
        governance.validate_card_boundaries(card)


def test_manifest_validation_accepts_exact_boundary_contract():
    governance.validate_governance_manifest(_valid_manifest_contract())


def test_manifest_validation_rejects_money_movement_boundary_escape():
    manifest = _valid_manifest_contract()
    manifest["boundaries"]["autonomous_money_movement_permitted"] = True
    with pytest.raises(ValueError, match="autonomous_money_movement_permitted"):
        governance.validate_governance_manifest(manifest)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda doc: doc["provenance"]["benchmark_rows"].update(synthetic=False), "synthetic"),
        (lambda doc: doc["provenance"].update(result_artifacts=None), "result artifact"),
        (
            lambda doc: doc["provenance"]["result_artifacts"].update(present=True),
            "presence disagrees",
        ),
        (lambda doc: doc["license"].update(dataset="mit"), "dataset license"),
        (
            lambda doc: doc["scanner"]["jsonl"].update(finance_entity_fixture_contract=False),
            "JSONL scanner contract",
        ),
    ],
)
def test_manifest_validation_rejects_provenance_license_tampering(mutate, match):
    manifest = _valid_manifest_contract()
    mutate(manifest)
    with pytest.raises(ValueError, match=match):
        governance.validate_governance_manifest(manifest)


def test_small_payload_carries_valid_governance_contract_and_use_boundaries(tmp_path):
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=1, artifacts=tmp_path / "empty-artifacts")

    manifest_path = out / "artifact_governance.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    governance.validate_governance_manifest(manifest)
    assert governance.scan_payload_tree(out) == []

    boundaries = manifest["boundaries"]
    assert boundaries["human_override_required"] is True
    assert boundaries["autonomous_money_movement_permitted"] is False
    assert boundaries["benchmark_rows_are_payment_instructions"] is False
    assert manifest["license"]["dataset"] == "cc-by-4.0"
    assert manifest["provenance"]["benchmark_rows"]["synthetic"] is True
    assert manifest["provenance"]["benchmark_rows"]["eval"]["seed"] == publish.EVAL_SEED
    assert manifest["provenance"]["benchmark_rows"]["train"]["seed"] == publish.TRAIN_SEED
    assert manifest["provenance"]["benchmark_rows"]["eval"]["sha256"] == governance.sha256_file(
        out / "data" / "eval.jsonl"
    )

    card = (out / "README.md").read_text(encoding="utf-8")
    assert "## Use boundaries" in card
    assert "https://creativecommons.org/licenses/by/4.0/" in card
    assert "Dataset attribution: LossBench contributors" in card
    assert "require a human operator to authorize every payment" in card
    assert "autonomous execution loop" in card


def _write_run_with_report_suffix(root: Path, suffix: str) -> Path:
    run = root / "2026-12-05T003713-openai_compat-seed7-steps1"
    run.mkdir(parents=True)
    generated_at = "2026-12-05T00:00:00+00:00"
    leaderboard = {
        "runner": "openai_compat",
        "cost_model": "reconciliation",
        "generated_at": generated_at,
        "max_steps": 1,
        "partial": False,
        "seed": 7,
        "n_tasks": 3,
        "trials": 1,
        "models": [
            {
                "model_id": "real-model-a",
                "severity_weighted_loss": 1.0,
                "pass_at_1": 1.0,
                "pass_k": 1.0,
                "parse_rate": 1.0,
                "error_rate": 0.0,
            }
        ],
    }
    (run / "leaderboard.json").write_text(json.dumps(leaderboard), encoding="utf-8")
    (run / "runconfig.json").write_text(
        json.dumps(
            {
                "run_id": run.name,
                "seed": 7,
                "runner": "openai_compat",
                "model_ids": ["real-model-a"],
                "trials": 1,
                "max_steps": 1,
                "n_tasks": 3,
                "cost_model": "reconciliation",
                "prompt_version": 2,
            }
        ),
        encoding="utf-8",
    )
    report = (
        "# LossBench Report\n\n## Metadata\n\n"
        "- cost_model: reconciliation\n\n"
        f"- generated_at: {generated_at}\n\n"
        "synthetic publication test\n"
    )
    (run / "report.md").write_text(report + suffix, encoding="utf-8")
    return run


def test_result_artifact_provenance_is_hashed_in_governance_manifest(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _write_run_with_report_suffix(artifacts, "\n")
    out = tmp_path / "payload"

    publish.build_payload(out, per_domain=1, artifacts=artifacts)
    manifest = json.loads((out / "artifact_governance.json").read_text(encoding="utf-8"))
    governance.validate_governance_manifest(manifest)
    result_info = manifest["provenance"]["result_artifacts"]
    assert result_info["present"] is True
    assert result_info["run_id"] == run.name
    assert set(result_info["sha256"]) == {"leaderboard.json", "runconfig.json", "report.md"}
    for name, digest in result_info["sha256"].items():
        assert digest == governance.sha256_file(run / name)
        assert digest == governance.sha256_file(out / "results" / name)


def test_secret_in_copied_result_artifact_aborts_before_payload_replacement(tmp_path):
    artifacts = tmp_path / "artifacts"
    secret_value = "governance-negative-control-value-0000000000000000"
    _write_run_with_report_suffix(artifacts, f"\ntoken = {secret_value}\n")
    out = tmp_path / "payload"

    with pytest.raises(ValueError, match="artifact governance scan failed") as excinfo:
        publish.build_payload(out, per_domain=1, artifacts=artifacts)

    message = str(excinfo.value)
    assert "results/report.md" in message
    assert "secret/secret_assignment" in message
    assert secret_value not in message
    assert not out.exists()


def test_email_in_copied_result_artifact_aborts_publication(tmp_path):
    artifacts = tmp_path / "artifacts"
    _write_run_with_report_suffix(artifacts, "\ncontact person@example.com\n")
    out = tmp_path / "payload"

    with pytest.raises(ValueError, match="pii/email_address"):
        publish.build_payload(out, per_domain=1, artifacts=artifacts)
    assert not out.exists()
