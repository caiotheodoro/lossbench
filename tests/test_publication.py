"""Publication-path tests: artifact discovery, payload byte-determinism and
the contract the published card has with the real seed-7 run.

These exist because the publisher used to read a flat
``artifacts/leaderboard.json`` that full_run never writes (runs live in
per-invocation subdirectories), so every built card reported "no model
results" while a completed real-inference run sat in the tree.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PUBLISH_PATH = _REPO_ROOT / "packaging" / "hf" / "publish.py"


def _load_publish():
    spec = importlib.util.spec_from_file_location("lossbench_hf_publish", _PUBLISH_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


publish = _load_publish()

_REAL_ROW = {
    "model_id": "real-model-a",
    "severity_weighted_loss": 10.0,
    "pass_at_1": 0.6,
    "pass_k": 0.6,
    "false_success_rate": None,
    "false_success_applicable": False,
    "parse_rate": 1.0,
    "error_rate": 0.0,
    "ece": 0.1,
}


def _make_run(
    root: Path,
    name: str,
    runner: str,
    *,
    partial: bool = False,
    seed: int = 7,
    n_tasks: int = 3000,
    prompt_version: int = 3,
    runconfig_runner: str | None = None,
) -> Path:
    run = root / name
    run.mkdir(parents=True)
    leaderboard = {
        "runner": runner,
        "cost_model": "reconciliation",
        "generated_at": "2026-12-05T00:00:00+00:00",
        "max_steps": 1,
        "partial": partial,
        "seed": seed,
        "n_tasks": n_tasks,
        "trials": 1,
        "models": [dict(_REAL_ROW)],
    }
    if partial:
        leaderboard["partial_note"] = "Synthetic partial run for publication-path tests."
    (run / "leaderboard.json").write_text(json.dumps(leaderboard))
    (run / "runconfig.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "seed": seed,
                "runner": runconfig_runner or runner,
                "model_ids": ["real-model-a"],
                "trials": 1,
                "max_steps": 1,
                "n_tasks": n_tasks,
                "cost_model": "reconciliation",
                "prompt_version": prompt_version,
            }
        )
    )
    (run / "report.md").write_text(
        "# LossBench Report\n\n## Metadata\n\n"
        "- cost_model: reconciliation\n\n"
        "- generated_at: 2026-12-05T00:00:00+00:00\n\n"
        f"# report for {name}\n"
    )
    return run


def test_discover_prefers_complete_real_run_over_newer_stub(tmp_path):
    real = _make_run(tmp_path, "2026-12-04T000000-openai_compat-seed7-steps1", "openai_compat")
    _make_run(tmp_path, "2026-12-05T000000-stub-seed7-steps1", "stub")
    assert publish.discover_run_dir(tmp_path) == real


def test_discover_prefers_complete_over_partial_real_run(tmp_path):
    real = _make_run(tmp_path, "2026-12-04T000000-openai_compat-seed7-steps1", "openai_compat")
    _make_run(
        tmp_path, "2026-12-05T000000-openai_compat-seed7-steps1", "openai_compat", partial=True
    )
    assert publish.discover_run_dir(tmp_path) == real


def test_discover_falls_back_to_stub_when_nothing_real(tmp_path):
    stub = _make_run(tmp_path, "2026-12-05T000000-stub-seed7-steps1", "stub")
    assert publish.discover_run_dir(tmp_path) == stub


def test_discover_empty_or_missing_artifacts(tmp_path):
    assert publish.discover_run_dir(tmp_path) is None
    assert publish.discover_run_dir(tmp_path / "nonexistent") is None


def test_build_payload_renders_real_results_from_nested_run(tmp_path):
    artifacts = tmp_path / "artifacts"
    _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    out = tmp_path / "payload"
    certificate = publish.build_payload(out, per_domain=20, artifacts=artifacts)
    assert certificate["valid"] is True
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "real-model-a" in card
    assert "No model results published" not in card
    assert (
        "Immutable legacy `total_cost` accounting fields are not sourced per-token prices" in card
    )
    assert "must not be displayed as zero, free, or per-task cost" in card
    # the shipped payload carries the run's own files under results/
    assert (out / "results" / "leaderboard.json").exists()
    assert (out / "results" / "report.md").exists()
    assert (out / "results" / "runconfig.json").exists()
    for relative in ("CHANGELOG.md", "CITATION.cff", "CONTRIBUTING.md", "metrics/definitions.md"):
        assert (out / relative).read_bytes() == (_REPO_ROOT / relative).read_bytes()


def test_build_payload_is_byte_deterministic(tmp_path):
    artifacts = tmp_path / "artifacts"
    _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    first = tmp_path / "first"
    second = tmp_path / "second"
    publish.build_payload(first, per_domain=20, artifacts=artifacts)
    publish.build_payload(second, per_domain=20, artifacts=artifacts)

    def tree(root: Path) -> dict:
        return {
            p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    a, b = tree(first), tree(second)
    assert set(a) == set(b)
    differ = [name for name in a if a[name] != b[name]]
    assert differ == []


def test_payload_prompt_contract_is_canonical_prompt_v2(tmp_path):
    """Shipped eval rows remain the immutable canonical prompt-v2 rows.

    Prompt v3 is the default for future runs; the canonical HF digest artifact
    is historical v2 provenance and is not rewritten by D074.
    """
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=5, artifacts=tmp_path / "empty-artifacts")
    first = json.loads((out / "data" / "eval.jsonl").read_text().splitlines()[0])
    assert "RULES:" in first["prompt"]
    assert "VALUE_DATE_MISMATCH" in first["prompt"]
    assert "signature" not in first


def test_canonical_payload_suite_pins_immutable_prompt_v2(monkeypatch, tmp_path):
    """The immutable canonical HF digest artifact remains v2 even though v3 is
    the future-run default; generation must not inherit mutable process state."""
    monkeypatch.setenv("LOSSBENCH_PROMPT_VERSION", "3")
    rows = publish._suite(101, 1)
    assert rows[0].domain == "reconciliation"
    assert "plain decimal" in rows[0].prompt
    assert "decimal.Decimal constructor" not in rows[0].prompt
    assert os.environ["LOSSBENCH_PROMPT_VERSION"] == "3"


def test_honest_limits_distinguish_future_v3_from_immutable_canonical_v2_rows():
    limits = publish._honest_limits(False)
    assert "Prompt version 3 states the exact mechanical decision rules" in limits
    assert "immutable canonical rows" in limits
    assert "prompt-v2 historical provenance" in limits
    assert "not every exact surface convention" in limits
    assert "not like-for-like prompt-v3 measurements" in limits
    # The old unconditional claim is false of the immutable v2 rows still shipped.
    assert "whether it can guess an unpublished convention" not in limits
    assert "Wave-4" not in limits
    assert "pre/post" not in limits


def test_card_never_carries_retracted_divergence_language(tmp_path):
    artifacts = tmp_path / "artifacts"
    _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=20, artifacts=artifacts)
    card = (out / "README.md").read_text(encoding="utf-8")
    for phrase in ("opposite orders", "answers more of the suite correctly than"):
        assert phrase not in card


@pytest.mark.parametrize("per_domain", [publish.EVAL_PER_DOMAIN])
def test_payload_against_committed_real_artifact(tmp_path, per_domain):
    """End-to-end: the repo's committed seed-7 run must be discovered and
    rendered, with coverage of the full shipped eval split at the D002 size.

    This is the regression test for the round-12 defect: the publisher
    reported no model results while the real artifact sat in a nested run
    directory.
    """
    artifacts = _REPO_ROOT / "artifacts"
    discovered = publish.discover_run_dir(artifacts)
    assert discovered is not None
    assert discovered.name == "2026-12-05T003713-openai_compat-seed7-steps1"

    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=per_domain, artifacts=artifacts)
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "qwen2.5-7b-instruct-q4_k_m" in card
    assert "phi-4-mini-instruct-q4_k_m" in card
    assert "covers all 3000 eval tasks" in card
    assert "No model results published" not in card
    assert "Erratum" in card  # archived report.md predates the version-aware limits

    eval_lines = (out / "data" / "eval.jsonl").read_text().splitlines()
    train_lines = (out / "data" / "train.jsonl").read_text().splitlines()
    assert len(eval_lines) == 3000
    assert len(train_lines) == 1500
    certificate = json.loads((out / "contamination_certificate.json").read_text())
    assert certificate["valid"] is True
    assert certificate["eval_seed"] == 7
    assert certificate["train_seed"] == 101
    assert certificate["train_tasks"] == 1500
    assert certificate["eval_tasks"] == 3000
    assert certificate["train_tasks_per_domain"] == 500
    assert certificate["eval_tasks_per_domain"] == 1000
    assert certificate["input_overlap"] == 0.0
    assert certificate["minhash_parameters"]["shingle_width"] == 5
    assert certificate["minhash_parameters"]["permutations"] == 128
    assert certificate["minhash_parameters"]["threshold"] == 0.8
    assert certificate["minhash_parameters"]["seed"] == 11
    minhash = certificate["minhash_near_duplicate"]
    assert minhash["near_duplicate_eval_rows"] == 231
    assert minhash["near_duplicate_eval_rate"] == 231 / 3000
    assert sum(row["count"] for row in minhash["nearest_similarity_histogram"]) == 3000
    assert "231 of 3000 eval rows" in card
    assert "not semantic decontamination" in card
    assert "exact/whitespace-normalised structural checks" in card
    assert "universal paraphrase detection" in card
    assert "paraphrase perturbations can evade" in card
    assert "at every leak fraction" not in card
    assert "detects injected leaks" not in card
    # the shipped result files are the committed artifact's, byte-for-byte
    for name in ("leaderboard.json", "runconfig.json", "report.md"):
        assert (out / "results" / name).read_bytes() == (discovered / name).read_bytes()


def test_seed_mismatch_discloses_unknown_coverage(tmp_path):
    artifacts = tmp_path / "artifacts"
    _make_run(
        artifacts,
        "2026-12-05T003713-openai_compat-seed7-steps1",
        "openai_compat",
        seed=2024,
        n_tasks=60,
    )
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=20, artifacts=artifacts)
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "records suite seed 2024, not the shipped eval seed 7" in card
    assert "coverage of the 60 rows" in card


def test_valid_n60_coverage_is_exact_stratified_domain_prefix(tmp_path):
    """A valid 60-task run against the default 3,000-row payload covers rows
    0-19, 1000-1019 and 2000-2019, not contiguous rows 0-59."""
    artifacts = tmp_path / "artifacts"
    _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=publish.EVAL_PER_DOMAIN, artifacts=artifacts)
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "covers 60 of the 3000 eval tasks" in card
    assert "exactly 60/3000 (2.0%)" in card
    assert "stratified per-domain prefix, not contiguous rows 0–59" in card
    assert "zero-based rows 0–19 in the `reconciliation` block" in card
    assert "zero-based rows 1000–1019 in the `payment_repair` block" in card
    assert "zero-based rows 2000–2019 in the `settlement` block" in card
    assert "covers only the first 60" not in card
    assert "prefix subset `n_tasks=60`" not in card


def test_missing_seed_at_full_count_has_unknown_coverage(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    for name in ("leaderboard.json", "runconfig.json"):
        path = run / name
        data = json.loads(path.read_text())
        del data["seed"]
        path.write_text(json.dumps(data))
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=20, artifacts=artifacts)
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "does not record its suite seed" in card
    assert "coverage of the 60 rows" in card
    assert "is unknown" in card
    assert "covers all 60 eval tasks" not in card
    assert "zero-based rows" not in card


def test_wrong_seed_at_full_count_has_unknown_coverage(tmp_path):
    artifacts = tmp_path / "artifacts"
    _make_run(
        artifacts,
        "2026-12-05T003713-openai_compat-seed7-steps1",
        "openai_compat",
        seed=2024,
        n_tasks=60,
    )
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=20, artifacts=artifacts)
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "records suite seed 2024, not the shipped eval seed 7" in card
    assert "coverage of the 60 rows" in card
    assert "is unknown" in card
    assert "covers all 60 eval tasks" not in card
    assert "zero-based rows" not in card


def test_payload_independent_of_source_mtimes(tmp_path):
    import os

    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    first = tmp_path / "first"
    second = tmp_path / "second"
    publish.build_payload(first, per_domain=20, artifacts=artifacts)
    # Make report.md much older than leaderboard.json and runconfig newer than
    # both. This used to change the emitted file set even though no bytes did.
    os.utime(run / "report.md", (1_000_000, 1_000_000))
    os.utime(run / "leaderboard.json", (2_000_000, 2_000_000))
    os.utime(run / "runconfig.json", (3_000_000, 3_000_000))
    publish.build_payload(second, per_domain=20, artifacts=artifacts)

    def tree(root: Path) -> dict:
        return {
            p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    assert tree(first) == tree(second)
    assert (second / "results" / "report.md").read_bytes() == (run / "report.md").read_bytes()


@pytest.mark.parametrize("missing", ["runconfig.json", "report.md"])
def test_real_results_missing_provenance_file_fails_closed(tmp_path, missing):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    (run / missing).unlink()
    out = tmp_path / "payload"
    with pytest.raises(ValueError, match="incomplete provenance"):
        publish.build_payload(out, per_domain=20, artifacts=artifacts)
    assert not out.exists()


def test_partial_runconfig_may_record_models_not_completed_in_leaderboard(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts,
        "2026-12-05T003713-openai_compat-seed7-steps1",
        "openai_compat",
        n_tasks=60,
        partial=True,
    )
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["partial_note"] = "Run aborted before aborted-before-completion completed."
    board_path.write_text(json.dumps(board))
    config_path = run / "runconfig.json"
    config = json.loads(config_path.read_text())
    config["model_ids"] = ["real-model-a", "aborted-before-completion"]
    config_path.write_text(json.dumps(config))
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=20, artifacts=artifacts)
    assert (out / "results" / "runconfig.json").exists()


def test_real_results_mismatched_runconfig_fails_closed(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    config_path = run / "runconfig.json"
    config = json.loads(config_path.read_text())
    config["n_tasks"] = 3000
    config_path.write_text(json.dumps(config))
    out = tmp_path / "payload"
    with pytest.raises(ValueError, match="provenance does not match"):
        publish.build_payload(out, per_domain=20, artifacts=artifacts)
    assert not out.exists()


def test_explicit_nonexistent_run_dir_fails_before_output(tmp_path):
    out = tmp_path / "payload"
    with pytest.raises(ValueError, match="explicit run directory does not exist"):
        publish.build_payload(
            out,
            per_domain=20,
            artifacts=tmp_path / "artifacts",
            run_dir=tmp_path / "typoed-run",
        )
    assert not out.exists()


def test_explicit_run_dir_without_leaderboard_fails_before_output(tmp_path):
    run = tmp_path / "empty-run"
    run.mkdir()
    out = tmp_path / "payload"
    with pytest.raises(ValueError, match="has no leaderboard.json"):
        publish.build_payload(out, per_domain=20, artifacts=tmp_path / "artifacts", run_dir=run)
    assert not out.exists()


def test_malformed_empty_newer_real_board_does_not_suppress_valid_partial(tmp_path):
    valid = _make_run(
        tmp_path,
        "2026-12-04T000000-openai_compat-seed7-steps1",
        "openai_compat",
        partial=True,
        n_tasks=60,
    )
    malformed = _make_run(
        tmp_path, "2026-12-05T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    board_path = malformed / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["models"] = []
    board_path.write_text(json.dumps(board))
    assert publish.discover_run_dir(tmp_path) == valid


def test_empty_real_board_fails_loudly_rather_than_no_results(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["models"] = []
    board_path.write_text(json.dumps(board))
    with pytest.raises(ValueError, match="has no model rows"):
        publish.build_payload(tmp_path / "payload", per_domain=20, artifacts=artifacts)


@pytest.mark.parametrize("bad_n_tasks", [0, -3, 61])
def test_invalid_leaderboard_n_tasks_fails_validation(tmp_path, bad_n_tasks):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    for name in ("leaderboard.json", "runconfig.json"):
        path = run / name
        data = json.loads(path.read_text())
        data["n_tasks"] = bad_n_tasks
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="positive integer divisible by 3"):
        publish.build_payload(tmp_path / "payload", per_domain=20, artifacts=artifacts)


def test_discover_does_not_treat_missing_partial_as_complete(tmp_path):
    complete = _make_run(tmp_path, "2026-12-04T000000-openai_compat-seed7-steps1", "openai_compat")
    missing = _make_run(tmp_path, "2026-12-05T000000-openai_compat-seed7-steps1", "openai_compat")
    board_path = missing / "leaderboard.json"
    board = json.loads(board_path.read_text())
    del board["partial"]
    board["n_tasks"] = 60
    board_path.write_text(json.dumps(board))
    assert publish.discover_run_dir(tmp_path) == complete
    note = publish._coverage_note(board, 60)
    assert "partial: unknown (partial key absent)" in note
    assert "partial: false" not in note


def test_runconfig_runner_cannot_promote_stub_over_real_leaderboard(tmp_path):
    real = _make_run(tmp_path, "2026-12-04T000000-openai_compat-seed7-steps1", "openai_compat")
    _make_run(
        tmp_path,
        "2026-12-05T000000-stub-seed7-steps1",
        "stub",
        runconfig_runner="openai_compat",
    )
    assert publish.discover_run_dir(tmp_path) == real


def test_small_per_domain_refuses_leaderboard_larger_than_shipped_eval(tmp_path):
    artifacts = tmp_path / "artifacts"
    _make_run(artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat")
    out = tmp_path / "payload"
    with pytest.raises(ValueError, match="exceeds the shipped eval task count"):
        publish.build_payload(out, per_domain=1, artifacts=artifacts)
    assert not out.exists()


def test_small_positive_per_domain_builds_when_no_leaderboard(tmp_path):
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=1, artifacts=tmp_path / "empty-artifacts")
    eval_lines = (out / "data" / "eval.jsonl").read_text().splitlines()
    assert len(eval_lines) == 3
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "All 3 eval tasks ship" in card
    assert "first 3000 of the 3" not in card


@pytest.mark.parametrize("per_domain", ["0", "-1"])
def test_cli_rejects_non_positive_per_domain_before_replacing_output(tmp_path, per_domain):
    import subprocess

    out = tmp_path / "payload"
    out.mkdir()
    sentinel = out / "sentinel"
    sentinel.write_text("keep me")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.publish_hf",
            "--dry-run",
            "--per-domain",
            per_domain,
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 2
    assert "must be >= 1" in result.stderr
    assert sentinel.read_text() == "keep me"


def test_cli_explicit_nonexistent_run_dir_fails_before_replacing_output(tmp_path):
    import subprocess

    out = tmp_path / "payload"
    out.mkdir()
    sentinel = out / "sentinel"
    sentinel.write_text("keep me")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.publish_hf",
            "--dry-run",
            "--per-domain",
            "1",
            "--run-dir",
            str(tmp_path / "typoed-run"),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 2
    assert "explicit run directory does not exist" in result.stderr
    assert sentinel.read_text() == "keep me"


@pytest.mark.parametrize(
    "field",
    [
        "pass_at_1",
        "pass_k",
        "pass_at_k",
        "retry_assisted_pass",
        "ece",
        "parse_rate",
        "error_rate",
        "false_success_rate",
    ],
)
@pytest.mark.parametrize("bad_value", [1.7, float("nan")])
def test_rate_metrics_reject_out_of_range_and_nonfinite(tmp_path, field, bad_value):
    """Rates are semantic measurements, not merely numeric JSON values."""
    import math

    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["models"][0][field] = bad_value
    board_path.write_text(json.dumps(board))
    with pytest.raises(ValueError) as excinfo:
        publish._results_table(board_path)
    message = str(excinfo.value)
    if math.isnan(bad_value):
        assert "not valid JSON" in message
        assert "non-finite JSON constant" in message
    else:
        assert f"field {field} must be a finite rate between 0 and 1" in message


@pytest.mark.parametrize("bad_loss", [-0.1, float("nan"), float("inf")])
def test_severity_weighted_loss_rejects_negative_and_nonfinite(tmp_path, bad_loss):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["models"][0]["severity_weighted_loss"] = bad_loss
    board_path.write_text(json.dumps(board))
    with pytest.raises(ValueError) as excinfo:
        publish._results_table(board_path)
    assert "severity_weighted_loss" in str(excinfo.value) or "not valid JSON" in str(excinfo.value)


@pytest.mark.parametrize(
    "field", ["total_cost", "mean_token_cost_usd_per_task", "mean_duration_ms"]
)
@pytest.mark.parametrize("bad_value", [-0.1, float("nan"), float("inf")])
def test_nonnegative_optional_measurements_reject_invalid_values(tmp_path, field, bad_value):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["models"][0][field] = bad_value
    if field == "mean_token_cost_usd_per_task":
        board["cost_reporting"] = {
            "schema": "lossbench-token-cost-reporting-v1",
            "rates_are_live_verified": False,
            "models": {
                "real-model-a": {
                    "status": "priced_from_user_supplied_rate_attestation",
                    "rate_source": "test fixture rate card",
                    "rate_date": "2026-12-10",
                }
            },
        }
    board_path.write_text(json.dumps(board))
    with pytest.raises(ValueError) as excinfo:
        publish._results_table(board_path)
    assert field in str(excinfo.value) or "not valid JSON" in str(excinfo.value)


def test_null_token_cost_requires_declared_unmetered_provenance(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["models"][0]["mean_token_cost_usd_per_task"] = None
    board_path.write_text(json.dumps(board))
    with pytest.raises(ValueError, match="without the token-cost reporting schema"):
        publish._results_table(board_path)

    board["cost_reporting"] = {
        "schema": "lossbench-token-cost-reporting-v1",
        "rates_are_live_verified": False,
        "models": {"real-model-a": {"status": "not_applicable_unmetered_endpoint_no_token_rate"}},
    }
    board_path.write_text(json.dumps(board))
    assert publish._results_table(board_path)


def test_numeric_token_cost_requires_valid_rate_source_provenance(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["models"][0]["mean_token_cost_usd_per_task"] = 0.01
    board["cost_reporting"] = {
        "schema": "lossbench-token-cost-reporting-v1",
        "rates_are_live_verified": False,
        "models": {
            "real-model-a": {
                "status": "priced_from_user_supplied_rate_attestation",
                "rate_source": "test fixture rate card",
                "rate_date": "not-a-date",
            }
        },
    }
    board_path.write_text(json.dumps(board))
    with pytest.raises(ValueError, match="valid rate source/date"):
        publish._results_table(board_path)


def test_strict_json_rejects_nonfinite_constant_before_rendering(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    board_path = run / "leaderboard.json"
    board_path.write_text(board_path.read_text().replace("0.6", "NaN", 1))
    with pytest.raises(ValueError, match="non-finite JSON constant NaN"):
        publish._results_table(board_path)


def test_cli_malformed_optional_ece_fails_without_replacing_existing_output(tmp_path):
    """The exact corrective-2 failure: malformed optional ECE must exit nonzero
    while a pre-existing payload sentinel survives byte-for-byte."""
    import subprocess

    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["models"][0]["ece"] = "not-a-number"
    board_path.write_text(json.dumps(board))

    out = tmp_path / "payload"
    out.mkdir()
    sentinel = out / "sentinel"
    sentinel.write_text("keep me")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.publish_hf",
            "--dry-run",
            "--per-domain",
            "20",
            "--artifacts",
            str(artifacts),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 2
    assert "field ece must be a finite rate between 0 and 1" in result.stderr
    assert sentinel.read_text() == "keep me"


def test_late_payload_build_failure_preserves_existing_output(tmp_path, monkeypatch):
    """Staging, not validation ordering alone, is the output-safety contract."""
    artifacts = tmp_path / "artifacts"
    _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    out = tmp_path / "payload"
    out.mkdir()
    sentinel = out / "sentinel"
    sentinel.write_text("keep me")

    def explode():
        raise RuntimeError("simulated late render/write failure")

    monkeypatch.setattr(publish, "_load_exporter", explode)
    with pytest.raises(RuntimeError, match="simulated late"):
        publish.build_payload(out, per_domain=20, artifacts=artifacts)
    assert sentinel.read_text() == "keep me"


def test_nonfinite_newer_board_fails_closed_when_no_valid_board_exists(tmp_path):
    """Strict JSON must not turn a corrupt real board into a silent no-results card."""
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["models"][0]["pass_at_1"] = float("nan")
    board_path.write_text(json.dumps(board))
    assert publish.discover_run_dir(artifacts) == run
    with pytest.raises(ValueError, match="non-finite JSON constant NaN"):
        publish.build_payload(tmp_path / "payload", per_domain=20, artifacts=artifacts)
    assert not (tmp_path / "payload").exists()


def test_impossible_rate_newer_board_does_not_suppress_valid_older_board(tmp_path):
    valid = _make_run(
        tmp_path, "2026-12-04T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    invalid = _make_run(
        tmp_path, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    board_path = invalid / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["models"][0]["pass_at_1"] = 1.7
    board_path.write_text(json.dumps(board))
    assert publish.discover_run_dir(tmp_path) == valid


def test_provenance_incomplete_newer_board_does_not_suppress_valid_older_board(tmp_path):
    """The exact discovery failure from corrective-2 verification: an
    unprovenanced newer board is not publishable, so the older valid board is
    both selected and rendered instead of publication merely failing closed."""
    valid = _make_run(
        tmp_path,
        "2026-12-04T000000-openai_compat-seed7-steps1",
        "openai_compat",
        partial=True,
        n_tasks=60,
    )
    incomplete = _make_run(
        tmp_path, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    (incomplete / "runconfig.json").unlink()

    assert publish.discover_run_dir(tmp_path) == valid
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=20, artifacts=tmp_path)
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "real-model-a" in card
    assert "Synthetic partial run" in card
    assert (out / "results" / "leaderboard.json").read_bytes() == (
        valid / "leaderboard.json"
    ).read_bytes()


@pytest.mark.parametrize("provenance_name", ["runconfig.json", "report.md"])
def test_nonregular_provenance_newer_board_does_not_suppress_valid_older(tmp_path, provenance_name):
    """A directory at a provenance path is malformed provenance, not a crash."""
    valid = _make_run(
        tmp_path,
        "2026-12-04T000000-openai_compat-seed7-steps1",
        "openai_compat",
        partial=True,
        n_tasks=60,
    )
    malformed = _make_run(
        tmp_path, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    (malformed / provenance_name).unlink()
    (malformed / provenance_name).mkdir()

    assert publish.discover_run_dir(tmp_path) == valid
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=20, artifacts=tmp_path)
    assert (out / "results" / "leaderboard.json").read_bytes() == (
        valid / "leaderboard.json"
    ).read_bytes()


def test_nonregular_leaderboard_newer_board_does_not_suppress_valid_older(tmp_path):
    valid = _make_run(
        tmp_path,
        "2026-12-04T000000-openai_compat-seed7-steps1",
        "openai_compat",
        partial=True,
        n_tasks=60,
    )
    malformed = _make_run(
        tmp_path, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    (malformed / "leaderboard.json").unlink()
    (malformed / "leaderboard.json").mkdir()

    assert publish.discover_run_dir(tmp_path) == valid


def test_permission_error_inspecting_leaderboard_does_not_crash_discovery(tmp_path, monkeypatch):
    """An inaccessible run path is malformed evidence, not silent/crashing input."""
    valid = _make_run(
        tmp_path,
        "2026-12-04T000000-openai_compat-seed7-steps1",
        "openai_compat",
        partial=True,
        n_tasks=60,
    )
    malformed = _make_run(
        tmp_path, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    blocked = (malformed / "leaderboard.json").resolve()
    real_lstat = publish.os.lstat

    def deny_lstat(path, *args, **kwargs):
        if Path(path) == blocked:
            raise PermissionError(13, "Permission denied", str(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(publish.os, "lstat", deny_lstat)
    assert publish.discover_run_dir(tmp_path) == valid


def test_permission_error_reading_leaderboard_does_not_crash_discovery(tmp_path, monkeypatch):
    valid = _make_run(
        tmp_path,
        "2026-12-04T000000-openai_compat-seed7-steps1",
        "openai_compat",
        partial=True,
        n_tasks=60,
    )
    malformed = _make_run(
        tmp_path, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    blocked = (malformed / "leaderboard.json").resolve()
    real_read_text = Path.read_text

    def deny_blocked_path(self, *args, **kwargs):
        if self.resolve() == blocked:
            raise PermissionError(13, "Permission denied", str(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny_blocked_path)
    assert publish.discover_run_dir(tmp_path) == valid


@pytest.mark.parametrize("provenance_name", ["runconfig.json", "report.md"])
def test_nonregular_provenance_fails_closed_when_it_is_the_only_board(tmp_path, provenance_name):
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    (run / provenance_name).unlink()
    (run / provenance_name).mkdir()
    with pytest.raises(ValueError, match="incomplete provenance"):
        publish.build_payload(tmp_path / "payload", per_domain=20, artifacts=artifacts)
    assert not (tmp_path / "payload").exists()


@pytest.mark.parametrize("provenance_name", ["runconfig.json", "report.md"])
def test_permission_error_reading_provenance_does_not_crash_discovery(
    tmp_path, monkeypatch, provenance_name
):
    """PermissionError is an unreadable provenance state, not a discovery crash."""
    valid = _make_run(
        tmp_path,
        "2026-12-04T000000-openai_compat-seed7-steps1",
        "openai_compat",
        partial=True,
        n_tasks=60,
    )
    malformed = _make_run(
        tmp_path, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    blocked = (malformed / provenance_name).resolve()
    real_read_text = Path.read_text

    def deny_blocked_path(self, *args, **kwargs):
        if self.resolve() == blocked:
            raise PermissionError(13, "Permission denied", str(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny_blocked_path)
    assert publish.discover_run_dir(tmp_path) == valid


def test_cli_directory_leaderboard_fails_without_traceback_or_replacement(tmp_path):
    import subprocess

    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    (run / "leaderboard.json").unlink()
    (run / "leaderboard.json").mkdir()
    out = tmp_path / "payload"
    out.mkdir()
    sentinel = out / "sentinel"
    sentinel.write_text("keep me")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.publish_hf",
            "--dry-run",
            "--per-domain",
            "20",
            "--artifacts",
            str(artifacts),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 2
    assert "leaderboard.json is missing or is not a regular readable file" in result.stderr
    assert "Traceback" not in result.stderr
    assert sentinel.read_text() == "keep me"


def test_cli_dangling_leaderboard_symlink_fails_without_traceback_or_replacement(tmp_path):
    """A malformed selected leaderboard cannot become a silent no-results payload."""
    import subprocess

    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    (run / "leaderboard.json").unlink()
    (run / "leaderboard.json").symlink_to("absent-target")
    out = tmp_path / "payload"
    out.mkdir()
    sentinel = out / "sentinel"
    sentinel.write_text("keep me")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.publish_hf",
            "--dry-run",
            "--per-domain",
            "20",
            "--artifacts",
            str(artifacts),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 2
    assert "leaderboard.json is a symlink" in result.stderr
    assert "Traceback" not in result.stderr
    assert sentinel.read_text() == "keep me"


def test_cli_symlink_loop_leaderboard_fails_without_traceback_or_replacement(tmp_path):
    import subprocess

    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    (run / "leaderboard.json").unlink()
    (run / "leaderboard.json").symlink_to("leaderboard.json")
    out = tmp_path / "payload"
    out.mkdir()
    sentinel = out / "sentinel"
    sentinel.write_text("keep me")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.publish_hf",
            "--dry-run",
            "--per-domain",
            "20",
            "--artifacts",
            str(artifacts),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 2
    assert "leaderboard.json" in result.stderr
    assert "Traceback" not in result.stderr
    assert sentinel.read_text() == "keep me"


def test_cli_directory_provenance_fails_without_traceback_or_replacement(tmp_path):
    """With no older valid board, malformed provenance is a controlled CLI error."""
    import subprocess

    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts, "2026-12-06T000000-openai_compat-seed7-steps1", "openai_compat", n_tasks=60
    )
    (run / "runconfig.json").unlink()
    (run / "runconfig.json").mkdir()
    out = tmp_path / "payload"
    out.mkdir()
    sentinel = out / "sentinel"
    sentinel.write_text("keep me")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.publish_hf",
            "--dry-run",
            "--per-domain",
            "20",
            "--artifacts",
            str(artifacts),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 2
    assert "incomplete provenance" in result.stderr
    assert "runconfig.json is not a regular file" in result.stderr
    assert "Traceback" not in result.stderr
    assert sentinel.read_text() == "keep me"


def _rewrite_single_row(run: Path, updates: dict, *, trials: int | None = None) -> Path:
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["models"][0].update(updates)
    if trials is not None:
        board["trials"] = trials
    board_path.write_text(json.dumps(board))
    return board_path


def _publication_test_run(artifacts: Path, n_tasks: int = 60) -> Path:
    return _make_run(
        artifacts, "2026-12-05T003713-openai_compat-seed7-steps1", "openai_compat", n_tasks=n_tasks
    )


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        (
            {"pass_at_1": 1.0, "pass_k": 1.0, "pass_at_k": 1.0, "parse_rate": 0.0},
            "a successful single-shot outcome must parse",
        ),
        (
            {
                "pass_at_1": 0.5,
                "pass_k": 0.5,
                "pass_at_k": 0.5,
                "parse_rate": 0.8,
                "error_rate": 0.8,
            },
            "parse and provider-error outcomes are disjoint",
        ),
        (
            {"pass_at_1": 1.0, "pass_k": 1.0, "pass_at_k": 1.0, "parse_rate": 0.0},
            "pass_at_1=1 exceeds parse_rate=0",
        ),
    ],
)
def test_joint_metric_validation_rejects_exact_rendered_contradictions(tmp_path, updates, match):
    """The three contradictory rows from round-13 verification never render."""
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board_path = _rewrite_single_row(run, updates)
    with pytest.raises(ValueError, match=match):
        publish._results_table(board_path)


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        (
            {"pass_at_1": 0.6, "pass_k": 0.7},
            "pass_k=0.7 exceeds pass_at_1=0.6",
        ),
        (
            {"pass_at_1": 0.7, "pass_k": 0.6, "pass_at_k": 0.6},
            "pass_at_1=0.7 exceeds pass_at_k=0.6",
        ),
        (
            {"pass_at_1": 0.7, "pass_k": 0.6},
            "both are the same single-trial quantity",
        ),
    ],
)
def test_joint_metric_validation_rejects_impossible_pass_ordering(tmp_path, updates, match):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board_path = _rewrite_single_row(run, updates)
    with pytest.raises(ValueError, match=match):
        publish._results_table(board_path)


def test_joint_metric_validation_accepts_coherent_multi_trial_ordering(tmp_path):
    """The ordering check is semantic, not a spurious demand that k=1."""
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board_path = _rewrite_single_row(
        run,
        {
            "pass_at_1": 0.5,
            "pass_at_k": 0.8,
            "pass_k": 0.2,
            "parse_rate": 0.5,
            "error_rate": 0.2,
        },
        trials=3,
    )
    table, _generated_at = publish._results_table(board_path)
    assert "real-model-a" in table


def test_boolean_max_steps_is_not_type_collapsed_to_single_shot(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board["max_steps"] = True
    board_path.write_text(json.dumps(board))
    with pytest.raises(ValueError, match="only the integer 1"):
        publish._results_table(board_path)


def test_resolving_leaderboard_symlink_is_rejected_as_noncanonical_artifact(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    canonical = run / "canonical-leaderboard.json"
    canonical.write_text((run / "leaderboard.json").read_text())
    (run / "leaderboard.json").unlink()
    (run / "leaderboard.json").symlink_to("canonical-leaderboard.json")
    with pytest.raises(ValueError, match="publication requires a regular artifact file"):
        publish._results_table(run / "leaderboard.json")


def test_joint_metric_validation_rejects_impossible_multi_trial_parse_rate(tmp_path):
    """Positive passes over two trials cannot coexist with zero parsed trials."""
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board_path = _rewrite_single_row(
        run,
        {
            "pass_at_1": 0.5,
            "pass_at_k": 0.8,
            "pass_k": 0.2,
            "parse_rate": 0.0,
            "error_rate": 0.0,
        },
        trials=2,
    )
    with pytest.raises(ValueError, match="successful trial outcomes require parse_rate"):
        publish._results_table(board_path)


def test_joint_metric_validation_rejects_nested_multi_trial_count_impossibility(tmp_path):
    """pass@k outcomes and extra all-of-k outcomes cannot overlap."""
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board_path = _rewrite_single_row(
        run,
        {
            "pass_at_1": 0.5,
            "pass_at_k": 0.5,
            "pass_k": 0.4,
            "parse_rate": 0.4,
            "error_rate": 0.0,
        },
        trials=2,
    )
    with pytest.raises(ValueError, match="successful trial outcomes require parse_rate"):
        publish._results_table(board_path)


def test_runconfig_integer_provenance_does_not_type_collapse(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board = json.loads((run / "leaderboard.json").read_text())
    original_config = json.loads((run / "runconfig.json").read_text())
    for key, malformed in (
        ("max_steps", True),
        ("max_steps", 1.0),
        ("seed", 7.0),
        ("trials", 1.0),
        ("n_tasks", 60.0),
    ):
        config = dict(original_config)
        config[key] = malformed
        (run / "runconfig.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match=f"{key}: runconfig has"):
            publish._require_matching_provenance(run / "leaderboard.json", board)


def test_runconfig_prompt_version_is_typed_and_known(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board = json.loads((run / "leaderboard.json").read_text())
    original_config = json.loads((run / "runconfig.json").read_text())

    for malformed in (True, False, "3", 3.0, 0, 4, None):
        config = dict(original_config)
        config["prompt_version"] = malformed
        (run / "runconfig.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match="prompt_version: runconfig has"):
            publish._require_matching_provenance(run / "leaderboard.json", board)

    for version in (1, 2, 3):
        config = dict(original_config)
        config["prompt_version"] = version
        (run / "runconfig.json").write_text(json.dumps(config))
        publish._require_matching_provenance(run / "leaderboard.json", board)

    # Historical pre-D011 artifacts carry no key and are classified as prompt v1
    # by the replay/publishing compatibility rule rather than rewritten.
    config = dict(original_config)
    config.pop("prompt_version")
    (run / "runconfig.json").write_text(json.dumps(config))
    publish._require_matching_provenance(run / "leaderboard.json", board)


def test_dangling_runconfig_symlink_is_malformed_presence_not_missing(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board = json.loads((run / "leaderboard.json").read_text())
    (run / "runconfig.json").unlink()
    (run / "runconfig.json").symlink_to("absent-target")
    with pytest.raises(ValueError, match="runconfig.json is a symlink"):
        publish._require_matching_provenance(run / "leaderboard.json", board)


def test_explicit_run_dir_symlink_alias_resolves_to_canonical_run_id(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    alias = tmp_path / "run-directory-link"
    alias.symlink_to(run, target_is_directory=True)
    publish.validate_size_override(20, artifacts, alias)


def test_explicit_run_dir_same_basename_symlink_also_resolves(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    external = tmp_path / "external"
    external.mkdir()
    alias = external / run.name
    alias.symlink_to(run, target_is_directory=True)
    publish.validate_size_override(20, artifacts, alias)


def test_discovered_run_dir_symlink_alias_resolves_to_canonical_target(tmp_path):
    outside = tmp_path / "outside-artifacts"
    run = _publication_test_run(outside)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    alias = artifacts / "run-directory-link"
    alias.symlink_to(run, target_is_directory=True)
    assert publish.discover_run_dir(artifacts) == run.resolve()
    publish.validate_size_override(20, artifacts)


def test_cli_discovered_run_dir_symlink_alias_publishes_canonical_target(tmp_path):
    import subprocess

    outside = tmp_path / "outside-artifacts"
    run = _publication_test_run(outside)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    alias = artifacts / "run-directory-link"
    alias.symlink_to(run, target_is_directory=True)
    out = tmp_path / "payload"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.publish_hf",
            "--dry-run",
            "--per-domain",
            "20",
            "--artifacts",
            str(artifacts),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "results" / "leaderboard.json").is_file()


def test_cli_explicit_run_dir_symlink_alias_publishes_canonical_target(tmp_path):
    import subprocess

    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    alias = tmp_path / "run-directory-link"
    alias.symlink_to(run, target_is_directory=True)
    out = tmp_path / "payload"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.publish_hf",
            "--dry-run",
            "--per-domain",
            "20",
            "--artifacts",
            str(artifacts),
            "--run-dir",
            str(alias),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "results" / "leaderboard.json").is_file()


def test_cli_absent_trials_null_provenance_fails_without_replacement(tmp_path):
    import subprocess

    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board.pop("trials")
    board_path.write_text(json.dumps(board))
    config = json.loads((run / "runconfig.json").read_text())
    config["trials"] = None
    (run / "runconfig.json").write_text(json.dumps(config))
    out = tmp_path / "payload"
    out.mkdir()
    sentinel = out / "sentinel"
    sentinel.write_text("keep me")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.publish_hf",
            "--dry-run",
            "--per-domain",
            "20",
            "--artifacts",
            str(artifacts),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 2
    assert "trials: runconfig has None" in result.stderr
    assert "Traceback" not in result.stderr
    assert sentinel.read_text() == "keep me"


def test_absent_leaderboard_trials_does_not_match_null_runconfig_trials(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board.pop("trials")
    board_path.write_text(json.dumps(board))
    config = json.loads((run / "runconfig.json").read_text())
    config["trials"] = None
    (run / "runconfig.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="trials: runconfig has None"):
        publish._require_matching_provenance(run / "leaderboard.json", board)


def test_jointly_absent_legacy_trials_remain_exactly_absent(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board.pop("trials")
    board_path.write_text(json.dumps(board))
    config = json.loads((run / "runconfig.json").read_text())
    config.pop("trials")
    (run / "runconfig.json").write_text(json.dumps(config))
    publish._require_matching_provenance(run / "leaderboard.json", board)


def test_absent_leaderboard_trials_does_not_match_present_integer(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board_path = run / "leaderboard.json"
    board = json.loads(board_path.read_text())
    board.pop("trials")
    board_path.write_text(json.dumps(board))
    with pytest.raises(ValueError, match="trials: runconfig has 1, expected <absent>"):
        publish._require_matching_provenance(run / "leaderboard.json", board)


def test_explicit_dangling_leaderboard_symlink_is_malformed_presence(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    (run / "leaderboard.json").unlink()
    (run / "leaderboard.json").symlink_to("absent-target")
    with pytest.raises(ValueError, match="leaderboard.json is a symlink"):
        publish.validate_size_override(20, artifacts, run)


def test_joint_metric_validation_rejects_numeric_retry_metric_in_single_shot(tmp_path):
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts)
    board_path = _rewrite_single_row(run, {"retry_assisted_pass": 0.6})
    with pytest.raises(ValueError, match="no retry-assisted measurement"):
        publish._results_table(board_path)


def test_joint_metric_validation_rejects_impossible_task_fraction_granularity(tmp_path):
    """A complete three-task run cannot have exactly one half of its tasks passing."""
    artifacts = tmp_path / "artifacts"
    run = _publication_test_run(artifacts, n_tasks=3)
    board_path = _rewrite_single_row(run, {"pass_at_1": 0.5, "pass_k": 0.5, "pass_at_k": 0.5})
    with pytest.raises(ValueError, match="not a count over 3 tasks"):
        publish._results_table(board_path)


def test_joint_metric_validation_skips_fraction_grid_for_partial_runs(tmp_path):
    """Interrupted boards have ambiguous completed denominators and are not overfit."""
    artifacts = tmp_path / "artifacts"
    run = _make_run(
        artifacts,
        "2026-12-05T003713-openai_compat-seed7-steps1",
        "openai_compat",
        partial=True,
        n_tasks=3,
    )
    board_path = _rewrite_single_row(run, {"pass_at_1": 0.5, "pass_k": 0.5, "pass_at_k": 0.5})
    table, _generated_at = publish._results_table(board_path)
    assert "real-model-a" in table


# --- run-input validation regressions (scripts/full_run.py) ---------------


def _load_full_run():
    spec = importlib.util.spec_from_file_location(
        "lossbench_full_run", _REPO_ROOT / "scripts" / "full_run.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


full_run_main = _load_full_run().main


@pytest.mark.parametrize("n_tasks", ["100", "1", "2", "-3", "0"])
def test_full_run_refuses_bad_n_tasks_before_any_output(tmp_path, n_tasks):
    """A non-divisible count used to be rounded down silently while the
    run metadata kept the requested number; zero or negative counts crashed
    after partial output. Both must now fail before the run directory or
    any artifact exists."""
    with pytest.raises(SystemExit):
        full_run_main(["--out", str(tmp_path), "--n-tasks", n_tasks, "--seed", "7"])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("n_tasks", ["1", "2"])
def test_full_run_nearest_valid_hint_never_suggests_zero(tmp_path, capsys, n_tasks):
    with pytest.raises(SystemExit):
        full_run_main(["--out", str(tmp_path), "--n-tasks", n_tasks, "--seed", "7"])
    err = capsys.readouterr().err
    assert "nearest valid: 3" in err
    assert "0 or 3" not in err


@pytest.mark.parametrize("trials", ["0", "-2"])
def test_full_run_refuses_non_positive_trials_before_any_output(tmp_path, trials):
    with pytest.raises(SystemExit):
        full_run_main(["--out", str(tmp_path), "--n-tasks", "30", "--trials", trials])
    assert list(tmp_path.iterdir()) == []


def test_documented_module_invocation_works():
    """`python -m packaging.hf.publish` is unfixable (PyPI packaging shadows
    the directory), so the documented module form is `scripts.publish_hf`;
    it must actually run."""
    import subprocess

    result = subprocess.run(
        [sys.executable, "-m", "scripts.publish_hf", "--help"],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 0
    assert "--dry-run" in result.stdout


def test_documented_module_invocation_builds_real_payload(tmp_path):
    """End-to-end dry run through the documented invocation at the publication
    size: the payload must carry the committed real run's rows, not the
    'no results' placeholder."""
    import subprocess

    out = tmp_path / "payload"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.publish_hf",
            "--dry-run",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "qwen2.5-7b-instruct-q4_k_m" in card
    assert "No model results published" not in card
