from lossbench.contamination import (
    answer_inclusive_signature,
    input_signature,
    leak_fraction_detected,
    monitor_report,
    signature_overlap,
    task_signature,
)
from lossbench.schema import Severity, Task

TRAIN_SIZE = 20
EVAL_SIZE = 20

_CURRENCIES = ("USD", "EUR", "BRL")
_BENEFICIARIES = ("Alpha", "Beta", "Gamma", "Delta", "Omega")
_SEVERITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")


def _make_task(i: int, id_prefix: str = "task") -> Task:
    amount = 1000.0 + i * 137.5
    currency = _CURRENCIES[i % len(_CURRENCIES)]
    beneficiary = _BENEFICIARIES[i % len(_BENEFICIARIES)]
    reference = f"REF-{i:04d}"
    value_date = f"2026-{1 + i % 12:02d}-{1 + (i * 7) % 28:02d}"
    prompt = (
        f"Reconcile payment {reference} of amount {amount} {currency} "
        f"to {beneficiary} on {value_date}."
    )
    return Task(
        id=f"{id_prefix}-{i:04d}",
        domain="reconciliation",
        prompt=prompt,
        initial_state={
            "reference": reference,
            "amount": amount,
            "currency": currency,
            "beneficiary": beneficiary,
            "value_date": value_date,
        },
        available_tools=["lookup", "verify"],
        policy_id="recon-v1",
        gold={"status": "match", "reference": reference},
        severity=Severity(_SEVERITIES[i % 4]),
        verifier="verifier_reconciliation",
        cost_model_ref="flat",
        difficulty=0.1 + (i % 10) / 10.0,
        seed=i * 7919,
    )


def _meta_only_copy(task: Task) -> Task:
    return task.model_copy(update={"id": f"{task.id}-meta", "seed": task.seed + 1})


def test_zero_overlap_clean_sets():
    train = [_make_task(i) for i in range(TRAIN_SIZE)]
    eval_set = [_make_task(TRAIN_SIZE + i) for i in range(EVAL_SIZE)]
    assert signature_overlap(train, eval_set) == 0.0
    report = monitor_report(train, eval_set)
    assert report["overlap"] == 0.0
    assert report["clean"] == 1.0
    # The inverted compatibility alias was retired after D053; reports carry
    # only explicitly named measurements.
    assert "false_fire" not in report
    # No leak set was supplied, so nothing was measured. This used to be 1.0.
    assert report["detection"] is None


def test_exact_copy_positive_control_at_injection_fractions():
    """Metadata-only exact copies are a positive control, not robustness evidence.

    The training and probe rows differ only in metadata fields excluded from the
    signatures, so every signature family must detect them. This control catches
    implementation regressions in membership/direction, but it is not evidence
    for detection of edited, paraphrased, or otherwise near-duplicate leaks.
    """
    eval_set = [_make_task(TRAIN_SIZE + i) for i in range(EVAL_SIZE)]
    for fraction in (0.05, 0.2, 0.5):
        n_leaked = int(EVAL_SIZE * fraction)
        leaked_sources = eval_set[:n_leaked]
        leaked = [_meta_only_copy(t) for t in leaked_sources]
        train = [_make_task(i) for i in range(TRAIN_SIZE)]
        train += [_meta_only_copy(t) for t in leaked_sources]
        report = monitor_report(train, eval_set, leaked)
        assert report["detection"] == 1.0
        assert report["detection_exact"] == 1.0
        assert report["detection_input"] == 1.0
        assert report["overlap"] > 0.0
        assert leak_fraction_detected(train, eval_set, leaked) == 1.0


def test_metadata_ignored():
    for i in range(40):
        task = _make_task(i)
        clone = _meta_only_copy(task)
        assert task.id != clone.id
        assert task_signature(task) == task_signature(clone)


def test_identical_content_detected():
    train = [_make_task(i) for i in range(TRAIN_SIZE)]
    eval_set = [_meta_only_copy(t) for t in train]
    assert signature_overlap(train, eval_set) == 1.0
    report = monitor_report(train, eval_set)
    assert report["overlap"] == 1.0
    assert report["clean"] == 0.0


def test_empty_train():
    tasks = [_make_task(i) for i in range(10)]
    assert signature_overlap([], tasks) == 0.0
    assert signature_overlap([], []) == 0.0
    report = monitor_report([], tasks)
    assert report["overlap"] == 0.0
    assert report["clean"] == 1.0
    assert report["detection"] is None


def test_signature_stability():
    task = _make_task(7)
    assert task_signature(task) == task_signature(task.model_copy(deep=True))
    sigs = {task_signature(_make_task(i)) for i in range(40)}
    assert len(sigs) == 40


# --- content signature, leak direction, template twins --------------------


def _generated(seed: int, n: int = 100):
    from lossbench.generate import generate_suite

    return generate_suite("reconciliation", seed=seed, n_tasks=n)


def _as_leaked_copy(task: Task, i: int, prompt_suffix: str = "") -> Task:
    """An eval task as it would appear in a scraped training set."""
    return task.model_copy(
        update={"id": f"leak-{i}", "seed": 999_000 + i, "prompt": task.prompt + prompt_suffix}
    )


def _add_edge_whitespace(value):
    if isinstance(value, dict):
        return {key: _add_edge_whitespace(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_add_edge_whitespace(item) for item in value]
    return f"  {value}\n" if isinstance(value, str) else value


def test_whitespace_edited_leak_is_caught_by_content_signature():
    """20 of 100 eval tasks copied into train with whitespace edits in the
    prompt and nested input-state strings. The exact signature sees nothing;
    whitespace-normalised answer-inclusive and input signatures see all."""
    from lossbench.contamination import content_signature, eval_overlap

    train, eval_set = _generated(101), _generated(7)
    leaked = eval_set[:20]
    copies = [
        _as_leaked_copy(t, i, " ").model_copy(
            update={"initial_state": _add_edge_whitespace(t.initial_state)}
        )
        for i, t in enumerate(leaked)
    ]
    assert all(
        copy.initial_state != source.initial_state
        for copy, source in zip(copies, leaked, strict=True)
    )
    dirty_train = train + copies

    assert signature_overlap(dirty_train, eval_set) == 0.0  # the exact-surface check: blind
    assert eval_overlap(dirty_train, eval_set, content_signature) == 0.20
    report = monitor_report(dirty_train, eval_set, leaked)
    assert report["overlap"] == 0.0
    assert report["content_overlap"] == 0.20
    assert report["input_overlap"] == 0.20
    assert report["clean"] == 0.0
    assert report["input_clean"] == 0.0
    assert report["detection"] == 1.0
    assert report["detection_input"] == 1.0
    assert report["detection_exact"] == 0.0


def test_exact_leak_is_caught_by_both_signatures():
    train, eval_set = _generated(101), _generated(7)
    leaked = eval_set[:20]
    dirty_train = train + [_as_leaked_copy(t, i) for i, t in enumerate(leaked)]
    report = monitor_report(dirty_train, eval_set, leaked)
    assert report["overlap"] > 0.0
    assert report["content_overlap"] == 0.20
    assert report["detection"] == report["detection_exact"] == 1.0
    assert report["clean"] == 0.0


def test_detection_is_zero_when_leaked_tasks_are_absent_from_train():
    """A task being in the eval set is not a leak. This used to score 1.0,
    because presence in EITHER set counted as detected."""
    train, eval_set = _generated(101), _generated(7)
    not_actually_leaked = eval_set[:20]
    report = monitor_report(train, eval_set, not_actually_leaked)
    assert report["detection"] == 0.0
    assert report["detection_exact"] == 0.0
    assert leak_fraction_detected(train, eval_set, not_actually_leaked) == 0.0
    assert report["clean"] == 1.0


def test_content_signature_ignores_prompt_and_metadata_only():
    from lossbench.contamination import content_signature

    task = _generated(7, 5)[0]
    reworded = task.model_copy(update={"prompt": "Completely different words.", "id": "z"})
    assert content_signature(task) == content_signature(reworded)
    assert task_signature(task) != task_signature(reworded)
    other_gold = task.model_copy(update={"gold": {**task.gold, "verdict": "SOMETHING_ELSE"}})
    assert content_signature(task) != content_signature(other_gold)


# --- gold-independent input signature ontology ---------------------------


def test_input_signature_excludes_gold_and_answer_inclusive_alias_is_compatible():
    from lossbench.contamination import content_signature

    task = _generated(7, 5)[0]
    altered = task.model_copy(update={"gold": {**task.gold, "control_mutation": True}})
    absent_gold = task.model_copy(update={"gold": {}})
    reworded = task.model_copy(update={"prompt": "different surface wording", "id": "copy"})
    def add_edge_whitespace(value):
        if isinstance(value, dict):
            return {key: add_edge_whitespace(item) for key, item in value.items()}
        if isinstance(value, list):
            return [add_edge_whitespace(item) for item in value]
        return f"  {value}\n" if isinstance(value, str) else value

    whitespace_state = add_edge_whitespace(task.initial_state)
    whitespace_copy = task.model_copy(update={"initial_state": whitespace_state})

    assert whitespace_copy.initial_state != task.initial_state
    assert input_signature(task) == input_signature(whitespace_copy)
    assert input_signature(task) == input_signature(altered)
    assert input_signature(task) == input_signature(absent_gold)
    assert input_signature(task) == input_signature(reworded)
    assert input_signature(task) != answer_inclusive_signature(task)
    assert answer_inclusive_signature(task) == content_signature(task)
    assert answer_inclusive_signature(task) != answer_inclusive_signature(altered)


def _gold_control_report(gold_update) -> dict:
    train, eval_set = _generated(101), _generated(7)
    leaked = eval_set[:20]
    copies = [
        t.model_copy(update={"id": f"input-copy-{i}", "seed": 910_000 + i, "gold": gold_update(t)})
        for i, t in enumerate(leaked)
    ]
    dirty_train = train + copies
    # `leaked` names the public eval tasks whose inputs entered training. The
    # altered/absent-gold copies are the training-side rows; passing those rows
    # as `leaked` would make exact matching trivially true by construction.
    return monitor_report(dirty_train, eval_set, leaked)


def test_altered_gold_input_copy_negative_control():
    """An input copied with an altered answer is invisible to exact and
    answer-inclusive signatures but visible to the input signature. The
    historical `clean` meaning remains unchanged rather than being rewritten."""

    def alter_value(value):
        if isinstance(value, bool):
            return not value
        if value is None:
            return "ALTERED_NONE_CONTROL"
        if isinstance(value, str):
            return f"ALTERED_{value}_CONTROL"
        return value

    def altered_gold(task: Task) -> dict:
        return {key: alter_value(value) for key, value in task.gold.items()}

    report = _gold_control_report(altered_gold)
    assert report["detection_input"] == 1.0
    assert report["detection"] == 0.0
    assert report["detection_exact"] == 0.0
    assert report["input_overlap"] == 0.20
    assert report["content_overlap"] == 0.0
    assert report["input_clean"] == 0.0
    assert report["clean"] == 1.0  # legacy exact+answer-inclusive meaning only


def test_absent_gold_input_copy_negative_control():
    """An input copied with the answer content absent (an empty gold mapping)
    is caught by the state/input signature even though no answer key exists to hash."""
    report = _gold_control_report(lambda task: {})
    assert report["detection_input"] == 1.0
    assert report["detection"] == 0.0
    assert report["detection_exact"] == 0.0
    assert report["input_overlap"] == 0.20
    assert report["content_overlap"] == 0.0
    assert report["input_clean"] == 0.0
    assert report["clean"] == 1.0


def test_answer_inclusive_overlap_implies_input_overlap_on_clean_generated_pair():
    train, eval_set = _generated(101), _generated(7)
    report = monitor_report(train, eval_set)
    assert report["content_overlap"] == report["answer_inclusive_overlap"] == 0.0
    assert report["input_overlap"] == 0.0
    assert report["input_clean"] == 1.0
    assert report["input_overlap"] >= report["content_overlap"]


def test_template_twin_rate_is_reported_as_a_number_not_a_verdict():
    """Twins are expected (shared templates); they must not flip `clean`."""
    from lossbench.contamination import template_signature

    train, eval_set = _generated(101, 200), _generated(7)
    report = monitor_report(train, eval_set)
    assert 0.0 <= report["template_twin_rate"] <= 1.0
    assert report["template_twin_rate"] >= report["content_overlap"]
    assert report["clean"] == 1.0
    task = eval_set[0]
    assert template_signature(task) == template_signature(
        task.model_copy(update={"id": "other", "prompt": task.prompt + " "})
    )
