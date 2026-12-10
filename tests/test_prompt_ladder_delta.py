"""Focused tests for the prompt v1/v2 stored-completion delta analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.prompt_ladder_delta import run as delta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/prompt_ladder_delta/results"


def test_committed_json_rebuilds_byte_exactly():
    document = delta.build_document()
    expected = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode("utf-8")
    assert (RESULTS / delta.JSON_NAME).read_bytes() == expected


def test_committed_markdown_rebuilds_byte_exactly():
    document = delta.build_document()
    expected = delta.render_markdown(document).encode("utf-8")
    assert (RESULTS / delta.MD_NAME).read_bytes() == expected


def test_check_gate_passes():
    assert delta.main(["--check"]) == 0


def test_check_gate_rejects_newline_byte_mutation(tmp_path, monkeypatch):
    """A clean rebuild passes, but LF-to-CRLF mutation is not normalized away."""
    monkeypatch.setattr(delta, "OUT_DIR", tmp_path)
    delta.write_outputs(delta.build_document())
    assert delta.main(["--check"]) == 0

    json_path = tmp_path / delta.JSON_NAME
    original = json_path.read_bytes()
    mutated = original.replace(b"\n", b"\r\n")
    assert mutated != original
    json_path.write_bytes(mutated)
    assert delta.main(["--check"]) == 1


def test_declared_pairing_fields_match_and_task_signatures_differ():
    v1 = delta.generate_suite_at_version(1)
    v2 = delta.generate_suite_at_version(2)
    identity = delta.verify_task_identity(v1, v2)
    assert identity["equality_checked_fields"] == list(delta.EQUALITY_CHECKED_TASK_FIELDS)
    assert {"id", "gold", "initial_state", "severity"} <= set(
        identity["equality_checked_fields"]
    )
    assert identity["all_checked_fields_equal"] is True
    assert all(identity["checked_field_equality"].values())
    assert identity["prompts_differ_count"] == len(v1)
    assert identity["task_signatures_differ_count"] == len(v1)
    assert "D013" in identity["task_signature_disclosure"]
    assert "identical_except_prompt" not in identity


def test_stored_prompt_hashes_match_regenerated_prompts():
    document = delta.build_document()
    for version in ("v1", "v2"):
        prov = document["prompt_provenance"][version]
        assert prov["mismatched"] == 0
        assert prov["unknown_task_id"] == 0
        assert prov["matched"] > 0


def test_exactly_one_paired_arm_and_it_is_the_15b():
    document = delta.build_document()
    assert document["paired_arm"] == "qwen2.5-1.5b-instruct-q4_k_m"
    context = document["readings"]["strict"]["context_arms"]
    assert set(context["v1_only"]) == {"qwen2.5-3b-instruct-q4_k_m"}
    assert set(context["v2_only"]) == {"llama-3.2-3b-instruct-q4_k_m"}


def test_replay_reproduces_the_committed_v1_leaderboard_pass_rates():
    """The replay is only meaningful if it reproduces what the runs recorded."""
    document = delta.build_document()
    v1_board = json.loads(
        (delta.V1_RUN / "leaderboard.json").read_text()
    )
    v2_board = json.loads(
        (delta.V2_RUN / "leaderboard.json").read_text()
    )
    paired = document["paired_arm"]

    def board_pass(board, arm):
        for row in board["models"]:
            if row["model_id"] == arm:
                return row["pass_at_1"]
        raise AssertionError(f"{arm} missing from leaderboard")

    v1_strict = document["readings"]["strict"]["paired"]["overall"]["v1_pass_rate"]
    v2_strict = document["readings"]["strict"]["paired"]["overall"]["v2_pass_rate"]
    assert v1_strict == pytest.approx(board_pass(v1_board, paired), abs=1e-9)
    assert v2_strict == pytest.approx(board_pass(v2_board, paired), abs=1e-9)


def test_flip_cell_counts_are_internally_consistent():
    document = delta.build_document()
    for reader in ("strict", "lenient"):
        cell = document["readings"][reader]["paired"]["overall"]
        n = cell["n_tasks"]
        total = (
            cell["flips_fail_to_pass"]
            + cell["flips_pass_to_fail"]
            + cell["both_pass"]
            + cell["both_fail"]
        )
        assert total == n
        assert cell["v1_pass"] == cell["both_pass"] + cell["flips_pass_to_fail"]
        assert cell["v2_pass"] == cell["both_pass"] + cell["flips_fail_to_pass"]
        by_domain = document["readings"][reader]["paired"]["by_domain"]
        assert sum(c["n_tasks"] for c in by_domain.values()) == n
        assert sum(c["v1_pass"] for c in by_domain.values()) == cell["v1_pass"]
        assert sum(c["v2_pass"] for c in by_domain.values()) == cell["v2_pass"]


def test_binomial_p_none_only_when_no_discordant_pairs():
    document = delta.build_document()
    for reader in ("strict", "lenient"):
        for cell in (
            [document["readings"][reader]["paired"]["overall"]]
            + list(document["readings"][reader]["paired"]["by_domain"].values())
        ):
            discordant = cell["flips_fail_to_pass"] + cell["flips_pass_to_fail"]
            if discordant == 0:
                assert cell["discordant_binomial_p_two_sided"] is None
            else:
                assert 0.0 < cell["discordant_binomial_p_two_sided"] <= 1.0


def test_flip_cell_unit():
    v1 = {"a": (True, False), "b": (False, False), "c": (True, False), "d": (False, False)}
    v2 = {"a": (True, False), "b": (True, False), "c": (False, False), "d": (False, False)}
    cell = delta.flip_cell(v1, v2, ["a", "b", "c", "d"])
    assert cell["flips_fail_to_pass"] == 1
    assert cell["flips_pass_to_fail"] == 1
    assert cell["both_pass"] == 1
    assert cell["both_fail"] == 1
    assert cell["delta_v2_minus_v1"] == pytest.approx(0.0)


def test_field_agreement_counts_answered_rows():
    document = delta.build_document()
    for version in ("v1", "v2"):
        for block in document["paired_field_agreement"][version].values():
            assert block["answered"] <= block["n"] == 40
            for field in block["fields"].values():
                assert 0 <= field["matched"] <= field["n"]
                assert field["rate"] == pytest.approx(field["matched"] / field["n"])


def test_status_forbids_overclaim_reading():
    document = delta.build_document()
    assert "post hoc" in document["status"]
    assert "not H1 evidence" in document["status"]
    assert "zero inference" in document["status"]
