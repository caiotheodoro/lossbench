"""Publication-path tests: artifact discovery, payload byte-determinism and
the contract the published card has with the real seed-7 run.

These exist because the publisher used to read a flat
``artifacts/leaderboard.json`` that full_run never writes (runs live in
per-invocation subdirectories), so every built card reported "no model
results" while a completed real-inference run sat in the tree.
"""

import importlib.util
import json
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
    prompt_version: int = 2,
    runconfig_runner: str | None = None,
) -> Path:
    run = root / name
    run.mkdir(parents=True)
    (run / "leaderboard.json").write_text(
        json.dumps(
            {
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
        )
    )
    (run / "runconfig.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "runner": runconfig_runner or runner,
                "prompt_version": prompt_version,
            }
        )
    )
    (run / "report.md").write_text(f"# report for {name}\n")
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
    # the shipped payload carries the run's own files under results/
    assert (out / "results" / "leaderboard.json").exists()
    assert (out / "results" / "report.md").exists()
    assert (out / "results" / "runconfig.json").exists()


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


def test_payload_prompt_contract_is_prompt_v2(tmp_path):
    """The shipped eval rows must carry the current prompt text: the v2
    contract states the reconciliation rules in the verifier's order."""
    out = tmp_path / "payload"
    publish.build_payload(out, per_domain=5, artifacts=tmp_path / "empty-artifacts")
    first = json.loads((out / "data" / "eval.jsonl").read_text().splitlines()[0])
    assert "RULES:" in first["prompt"]
    assert "VALUE_DATE_MISMATCH" in first["prompt"]
    assert "signature" not in first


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
    assert "is not the shipped eval split" in card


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
        full_run_main(
            ["--out", str(tmp_path), "--n-tasks", n_tasks, "--seed", "7"]
        )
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
