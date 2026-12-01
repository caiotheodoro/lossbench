from lossbench.contamination import (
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
    # Deprecated alias, one release: same value under the old (inverted) name.
    assert report["false_fire"] == report["clean"]
    # No leak set was supplied, so nothing was measured. This used to be 1.0.
    assert report["detection"] is None


def test_full_detection_at_any_leak_fraction():
    eval_set = [_make_task(TRAIN_SIZE + i) for i in range(EVAL_SIZE)]
    for fraction in (0.05, 0.2, 0.5):
        n_leaked = int(EVAL_SIZE * fraction)
        leaked_sources = eval_set[:n_leaked]
        leaked = [_meta_only_copy(t) for t in leaked_sources]
        train = [_make_task(i) for i in range(TRAIN_SIZE)]
        train += [_meta_only_copy(t) for t in leaked_sources]
        report = monitor_report(train, eval_set, leaked)
        assert report["detection"] >= 1.0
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


def test_whitespace_edited_leak_is_caught_by_content_signature():
    """20 of 100 eval tasks copied into train with one trailing space in the
    prompt. The exact signature sees nothing; the content signature sees all."""
    from lossbench.contamination import content_signature, eval_overlap

    train, eval_set = _generated(101), _generated(7)
    leaked = eval_set[:20]
    dirty_train = train + [_as_leaked_copy(t, i, " ") for i, t in enumerate(leaked)]

    assert signature_overlap(dirty_train, eval_set) == 0.0  # the old check: blind
    assert eval_overlap(dirty_train, eval_set, content_signature) == 0.20
    report = monitor_report(dirty_train, eval_set, leaked)
    assert report["overlap"] == 0.0
    assert report["content_overlap"] == 0.20
    assert report["clean"] == 0.0
    assert report["detection"] == 1.0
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
