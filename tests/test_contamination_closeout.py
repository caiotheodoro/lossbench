"""Issue-16 closeout regressions for contamination scope and provenance."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

from lossbench.contamination.monitor import monitor_report
from lossbench.generate import generate_suite
from lossbench.run import provenance
from lossbench.schema import Severity, Task

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_CERTIFICATE = (
    ROOT / "artifacts/2026-12-05T003713-openai_compat-seed7-steps1/contamination_certificate.json"
)
INPUT_ONLY_AUDIT = (
    ROOT / "derived-artifacts/contamination-input-only-seed7/contamination_input_only.json"
)


def test_monitor_report_has_no_inverted_false_fire_or_default_detection() -> None:
    train = generate_suite("reconciliation", seed=101, n_tasks=3)
    eval_set = generate_suite("reconciliation", seed=7, n_tasks=3)
    report = monitor_report(train, eval_set)

    assert "false_fire" not in report
    assert report["detection"] is None
    assert report["detection_exact"] is None
    assert report["detection_input"] is None

    source = (ROOT / "src/lossbench/contamination/monitor.py").read_text(encoding="utf-8")
    assert not re.search(r"[\"']false_fire[\"']\s*:", source)
    assert not re.search(r"detection\s*=\s*1\.0\b", source)


def test_public_contamination_surfaces_do_not_reintroduce_tautological_claim() -> None:
    surfaces = [
        ROOT / "README.md",
        ROOT / "docs/CLAIMS.md",
        ROOT / "docs/CONTAMINATION.md",
        ROOT / "docs/paper/lossbench-draft.md",
        ROOT / "src/lossbench/publish/hf.py",
        *sorted((ROOT / "docs/blog").glob("*.md")),
    ]
    withdrawn = (
        "detects injected leaks at 1.0 at every fraction",
        "1.0 at every leak fraction",
        "at every leak fraction",
        "metadata-only copies show robust detection",
        "robust leak detection at 1.0",
    )
    for path in surfaces:
        text = path.read_text(encoding="utf-8")
        for phrase in withdrawn:
            assert phrase not in text, f"{path} reintroduced withdrawn claim: {phrase}"

    bounded_surfaces = [
        ROOT / "docs/CLAIMS.md",
        ROOT / "docs/CONTAMINATION.md",
        ROOT / "docs/paper/lossbench-draft.md",
        ROOT / "docs/blog/lossbench-launch.md",
        ROOT / "src/lossbench/publish/hf.py",
    ]
    for path in bounded_surfaces:
        text = path.read_text(encoding="utf-8")
        assert "paraphrase" in text
        assert "semantic decontamination" in text
        assert any(
            boundary in text
            for boundary in (
                "evade",
                "not semantic decontamination",
                "neither semantic decontamination",
                "detect 0.0 under the tested partial-paraphrase",
            )
        ), f"{path} lost the measured detector boundary"


def test_historical_certificate_interpretation_is_post_hoc_and_byte_bound() -> None:
    certificate_bytes = HISTORICAL_CERTIFICATE.read_bytes()
    certificate = json.loads(certificate_bytes)
    audit = json.loads(INPUT_ONLY_AUDIT.read_text(encoding="utf-8"))

    # The real-run certificate is immutable historical evidence. It predates the
    # input-signature and MinHash schema, so those fields must be supplied only by
    # explicitly labelled post hoc audits rather than retroactive edits.
    assert "input_overlap" not in certificate
    assert "minhash_parameters" not in certificate
    assert "method" not in certificate
    assert audit["provenance"]["source_certificate_sha256"] == hashlib.sha256(
        certificate_bytes
    ).hexdigest()
    assert audit["analysis_type"].startswith("post hoc structural audit")
    assert audit["historical_compatibility"]["old_certificates_are_not_rewritten_or_regraded"]
    assert audit["historical_compatibility"]["content_signature_still_includes_gold"]

    historical_values = audit["canonical_pair"]["historical_certificate_values"]
    assert historical_values == {
        key: certificate[key]
        for key in ("signature_overlap", "content_overlap", "template_twin_rate", "clean")
    }

    controls = {row["name"]: row for row in audit["negative_controls"]}
    assert "copy the input and answer exactly" in controls["verbatim_answer_present"]["mutation"]
    assert controls["verbatim_answer_present"]["measured"]["exact_detection"] == 1.0
    assert controls["altered_gold"]["measured"]["input_detection"] == 1.0
    assert controls["altered_gold"]["measured"]["answer_inclusive_detection"] == 0.0


def _fake_task(domain: str, seed: int, index: int) -> Task:
    return Task(
        id=f"{domain}-{seed}-{index}",
        domain=domain,
        prompt=f"synthetic certificate threading probe {domain} {seed} {index}",
        initial_state={"domain": domain, "seed": seed, "index": index},
        available_tools=[],
        policy_id="certificate-threading-test",
        gold={"index": index},
        severity=Severity.LOW,
        verifier="certificate-threading-test",
        cost_model_ref="flat",
        difficulty=0.0,
        seed=seed,
    )


def test_future_certificate_threads_requested_eval_size_and_provenance(monkeypatch) -> None:
    generation_calls: list[tuple[str, int, int]] = []

    def fake_generate_suite(domain: str, seed: int, n_tasks: int) -> list[Task]:
        generation_calls.append((domain, seed, n_tasks))
        return [_fake_task(domain, seed, index) for index in range(n_tasks)]

    def fake_minhash(train: list[Task], eval_set: list[Task]) -> dict:
        return {
            "method": "lossbench-input-state-minhash-v1",
            "parameters": {"document": "test canonical input document"},
            "train_rows": len(train),
            "eval_rows": len(eval_set),
            "near_duplicate_eval_rows": 0,
            "near_duplicate_eval_rate": 0.0,
            "max_nearest_similarity": 0.0,
            "nearest_similarity_histogram": [],
            "nearest": [],
        }

    monkeypatch.setattr(provenance, "generate_suite", fake_generate_suite)
    monkeypatch.setattr(provenance, "audit_task_inputs", fake_minhash)

    for n_tasks in (9, 12):
        calls_before = len(generation_calls)
        certificate = provenance._certificate(
            SimpleNamespace(n_tasks=n_tasks, seed=7), use_stub=True
        )
        new_calls = generation_calls[calls_before:]
        eval_calls = [(domain, n) for domain, seed, n in new_calls if seed == 7]
        per_domain = n_tasks // len(provenance.DOMAINS)
        assert eval_calls == [(domain, per_domain) for domain in provenance.DOMAINS]
        assert certificate["eval_seed"] == 7
        assert certificate["eval_tasks"] == n_tasks
        assert certificate["eval_tasks_per_domain"] == per_domain
        assert certificate["train_tasks"] == (
            certificate["train_tasks_per_domain"] * len(provenance.DOMAINS)
        )
        assert certificate["method"]["exact_signatures"]
        assert certificate["method"]["near_duplicate"] == "lossbench-input-state-minhash-v1"
        assert certificate["minhash_parameters"] == {
            "shingle_width": 5,
            "permutations": 128,
            "threshold": 0.8,
            "seed": 11,
            "document": "test canonical input document",
        }
        assert certificate["minhash_near_duplicate"]["eval_rows"] == n_tasks
