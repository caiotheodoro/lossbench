"""Full benchmark run: generate -> evaluate -> audit -> certificate -> report.

Produces the P3.6 release artifacts under a per-run directory
``artifacts/<run_id>/`` (run_id = UTC timestamp + runner + seed + max_steps)
so runs from different invocations never pile up in one directory:

    artifacts/<run_id>/leaderboard.json                machine-readable results, incl. floors
    artifacts/<run_id>/intervals.json                  paired task-bootstrap intervals, arm pairs
    artifacts/<run_id>/report.md                       frontier report (losses, sensitivities)
    artifacts/<run_id>/contamination_certificate.json  train/eval split certificate
    artifacts/<run_id>/model_cards/*.md                per-model cards
    artifacts/<run_id>/runconfig.json                  seed / runner / models / git revision
    artifacts/<run_id>/workload.duckdb                 audit ledger (fresh file per run)
    artifacts/<run_id>/completions.jsonl               every completion (real runs only)
    artifacts/<run_id>/artifact_manifest.json          hash/file manifest (real runs only)

The default runner is the deterministic stub (gold-keyed by task_id), so the
full pipeline runs anywhere with zero API keys. When LOSSBENCH_API_KEY is set
(plus LOSSBENCH_BASE_URL or --base-url), an OpenAI-compatible runner is used
for real inference. A real run must name its models (--models), and must
either set --max-cost with a sourced --price for every model or say
--unmetered: a spend ceiling over an unpriced model never fires. Every completion
is written to completions.jsonl, and --replay-completions re-scores a run from
that file with zero calls (labelled `replay`, never H1 evidence). Replay
requires the sibling runconfig.json, exactly validates and pins its recorded
prompt version internally, and preflights stored prompt/call provenance before
writing replay output state.

Every run, stub or real, also scores three key-free arms on the same suite
(lossbench.runners.floors): a modal-constant floor, an input-blind enumerator
and a rule-oracle ceiling. They are the only non-degenerate numbers a stub
run contains, and the reference points a real run is read against.

The scored configuration is oracle-free single-shot (--max-steps 1, the
default). --max-steps > 1 is schema-recovery only: model-visible feedback is
restricted to the published output contract and carries no pass@1. The frozen
corrective harness is reachable only through the explicitly labelled
legacy/replay machinery and is oracle-contaminated retry-assisted non-evidence
for pass@1 or H1 when it uses verifier feedback.

Usage:
    uv run python -m scripts.full_run --out artifacts --seed 7 --n-tasks 300
"""

import argparse
import json
import math
import os
from collections.abc import Sequence
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from lossbench.artifact_manifest import write_manifest
from lossbench.costs.registry import (
    load_cost_profile,
    wholly_unsourced_cost_profile_refusal,
)
from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.prompt import pinned_prompt_version, prompt_version
from lossbench.ledger import AuditLedger
from lossbench.metrics.bootstrap import DEFAULT_RESAMPLES, DEFAULT_SEED
from lossbench.metrics.contract import same_sample_metric_contract
from lossbench.report.frontier import frontier_report
from lossbench.run.arms import _evaluate_arm, _evaluate_model
from lossbench.run.common import (
    CLASS_LLM,
    CLASS_LLM_RETRY,
    CLASS_REPLAY,
    METRIC_VERSION,
    MODEL_IDS,
    RUNNER_REAL,
    RUNNER_REPLAY,
    RUNNER_STUB,
    STUB_BANNER,
    TRAIN_SEED,
)
from lossbench.run.inference import _paired_intervals
from lossbench.run.pricing import (
    TOKEN_COST_SCHEMA,
    emit_token_cost_row,
    endpoint_cost_reporting,
    parse_price_sources,
    parse_prices,
    real_run_refusals,
    validate_token_cost_rows,
)
from lossbench.run.provenance import _certificate, _provenance, _public_url
from lossbench.run.regimes import (
    HARNESS_LEGACY_FROZEN,
    HARNESS_ORACLE_FREE,
    REGIME_STAMP_KEYS,
    HarnessSelection,
    regime_values_match,
    run_metadata_for_selection,
    selection_for_harness_id,
)
from lossbench.run.report import (
    _fmt_ci,
    _fmt_separated,
    _honest_limits,
    _interval_notes,
    _write_model_card,
)
from lossbench.run.scoring import (
    _calibration,
    _row,
    _severity_weighted_loss_with_raw,
)
from lossbench.runners.budget import BudgetExceeded, BudgetTracker
from lossbench.runners.floors import FLOOR_ARMS, make_floor_runner
from lossbench.runners.openai_compat import DEFAULT_MAX_TOKENS
from lossbench.runners.recording import (
    COMPLETIONS_FILE,
    CompletionLog,
    ReplaySource,
    prompt_sha256,
)
from lossbench.util.strict_json import strict_json_loads


def _recorded_trial_seed_base(replay: ReplaySource, trials: int) -> int:
    """Base of the consecutive trial-seed keys in a completions file.

    Replays must address the seed values the original run actually recorded.
    Artifacts written before the seed plumbing fix used base 1 even when the
    suite generation seed was 7; inferring the recorded base preserves those
    frozen bytes without relabelling them. A non-consecutive or wrong-sized
    seed set is malformed input, not a licence to guess.
    """
    seeds = replay.trial_seeds()
    if not seeds or len(seeds) != trials or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds
    ):
        raise ValueError(
            f"completions record trial seeds {seeds}, not exactly {trials} integer seeds"
        )
    expected = list(range(seeds[0], seeds[0] + trials))
    if seeds != expected:
        raise ValueError(f"completions record non-consecutive trial seeds {seeds}")
    return seeds[0]


def _recorded_runconfig(completions_path: Path) -> dict | None:
    runconfig_path = completions_path.parent / "runconfig.json"
    if not runconfig_path.exists():
        return None
    try:
        value = strict_json_loads(runconfig_path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(
            "runconfig beside completions is present but unreadable or malformed"
        ) from exc
    if not isinstance(value, dict) or not value:
        raise ValueError("runconfig beside completions is present but not a nonempty object")
    return value


def _recorded_prompt_version(runconfig: dict) -> int:
    """Exact prompt version recorded in a sibling runconfig.

    A missing key is the governed historical encoding of version 1. A present
    value must already be the strict JSON integer 1, 2, or 3: strings (including
    whitespace/sign/leading-zero spellings), booleans, floats, nulls, and other
    coercible values are malformed provenance, never versions to guess.
    """
    if "prompt_version" not in runconfig:
        return 1
    value = runconfig["prompt_version"]
    if type(value) is not int or value not in (1, 2, 3):
        raise ValueError(
            "runconfig beside completions has invalid prompt_version; "
            f"expected strict integer 1, 2, or 3, got {value!r}"
        )
    return value


def _replay_prompt_provenance_errors(
    replay: ReplaySource, seed: int, n_tasks: int
) -> list[str]:
    """Fail-closed preflight of initial-call prompt hashes under the pinned version.

    This regeneration happens only after the sibling runconfig version has been
    exactly validated and pinned. It runs before the replay output directory is
    created so mixed or malformed prompt provenance cannot leave a misleading
    partial runconfig that appears to belong to one prompt condition.
    """
    prompts: dict[str, str] = {}
    for domain in DOMAINS:
        for task in generate_suite(domain, seed=seed, n_tasks=n_tasks // len(DOMAINS)):
            prompts[task.id] = task.prompt
    errors: list[str] = []
    ordered = sorted(
        replay._records.items(), key=lambda item: tuple(map(str, item[0]))
    )
    for key, record in ordered:
        arm, task_id, trial_seed, step = key
        if step != 0:
            continue
        recorded_hash = record.get("prompt_sha256")
        expected_prompt = prompts.get(task_id)
        if expected_prompt is None:
            errors.append(f"{key}: no regenerated task for recorded task_id")
            continue
        if not isinstance(recorded_hash, str):
            errors.append(f"{key}: prompt_sha256 is missing or not a string")
            continue
        expected_hash = prompt_sha256(expected_prompt)
        if recorded_hash != expected_hash:
            errors.append(
                f"{key}: recorded prompt hash does not match the runconfig-pinned "
                f"prompt version (arm {arm}, seed {trial_seed})"
            )
    return errors


def _recorded_harness_selection(completions_path: Path) -> HarnessSelection | None:
    """Harness recorded beside a completions file, or None for legacy bytes."""

    runconfig = _recorded_runconfig(completions_path)
    if not runconfig:
        return None
    harness_id = runconfig.get("harness_id")
    if harness_id is None:
        identity_keys = [key for key in REGIME_STAMP_KEYS if key != "max_steps"]
        present = [key for key in identity_keys if key in runconfig]
        if present:
            raise ValueError(
                "runconfig beside completions has partial regime provenance "
                "without harness_id: " + ", ".join(present)
            )
        return None
    selection = selection_for_harness_id(harness_id)
    if selection is None:
        raise ValueError(
            "runconfig beside completions has no recognized harness_id; "
            "refusing to guess the evaluation regime"
        )
    recorded_steps = runconfig.get("max_steps")
    if (
        isinstance(recorded_steps, bool)
        or not isinstance(recorded_steps, int)
        or recorded_steps < 1
    ):
        raise ValueError("runconfig beside completions has invalid max_steps")
    expected = run_metadata_for_selection(selection, recorded_steps)
    mismatched = [
        key
        for key in REGIME_STAMP_KEYS
        if key not in runconfig
        or type(runconfig[key]) is not type(expected[key])
        or runconfig[key] != expected[key]
    ]
    if mismatched:
        raise ValueError(
            "runconfig beside completions has missing/mismatched regime "
            "provenance: " + ", ".join(mismatched)
        )
    return selection


def _completion_regime_mismatches(replay: ReplaySource, expected: dict) -> list[tuple]:
    """Recorded calls whose regime stamps are absent or not type-exact."""

    return sorted(
        key
        for key, record in replay._records.items()
        if not regime_values_match(record, expected)
    )


def _recorded_cost_reporting(completions_path: Path) -> dict | None:
    """Cost reporting declared by the runconfig beside a completions file.

    Historical artifacts predate token-cost schema disclosure. They remain
    replayable in their legacy shape; new runs declare TOKEN_COST_SCHEMA and
    their replays must reproduce that shape rather than silently reverting
    to the ambiguous total_cost column.
    """
    runconfig_path = completions_path.parent / "runconfig.json"
    if not runconfig_path.exists():
        return None
    try:
        runconfig = strict_json_loads(runconfig_path.read_text())
    except (OSError, ValueError):
        return None
    raw_endpoint = runconfig.get("endpoint")
    endpoint = raw_endpoint if isinstance(raw_endpoint, dict) else {}
    reporting = endpoint.get("cost_reporting")
    if not isinstance(reporting, dict):
        raw_replay = runconfig.get("replay")
        replay = raw_replay if isinstance(raw_replay, dict) else {}
        reporting = replay.get("cost_reporting")
    if isinstance(reporting, dict):
        return reporting
    # A real historical artifact with endpoint metadata but no cost schema is
    # a legacy replay: preserve its frozen total_cost row shape. A bare or
    # malformed completions file has no cost provenance at all and is refused.
    return {} if endpoint else None


def _main_impl(
    argv: Sequence[str] | None = None, *, provenance_stack: ExitStack | None = None
) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n-tasks", type=int, default=300)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--cost-model", default="reconciliation")
    parser.add_argument(
        "--models",
        default=None,
        help="comma-separated model ids to evaluate (default: the placeholder set)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1,
        help=(
            "1 (default) is the scored clean single-shot configuration. >1 under "
            "the oracle-free harness is schema-recovery only: retries may carry "
            "published contract failures, never verifier/gold information, and "
            "are not pass@1"
        ),
    )
    parser.add_argument(
        "--harness",
        choices=(HARNESS_ORACLE_FREE, HARNESS_LEGACY_FROZEN),
        default=None,
        help=(
            "evaluation harness. New runs default to oracle-free; "
            "legacy-frozen is only for explicitly labelled immutable-evidence "
            "replays or byte-reproduction gates"
        ),
    )
    parser.add_argument(
        "--legacy-byte-reproduction",
        action="store_true",
        help=(
            "machinery gate only: reproduce an under-stamped legacy artifact's "
            "byte shape with the frozen harness; never a new measurement"
        ),
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=0.0,
        help="hard USD ceiling for the whole run; 0 means unlimited",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint")
    parser.add_argument(
        "--price",
        action="append",
        default=[],
        metavar="MODEL=IN,OUT",
        help=(
            "price of one model in USD per 1M prompt,completion tokens; "
            "repeat per model. Requires matching --price-source metadata"
        ),
    )
    parser.add_argument(
        "--price-source",
        action="append",
        default=[],
        metavar="MODEL=YYYY-MM-DD=SOURCE",
        help=(
            "offline source/date attestation for one model's --price; repeat per "
            "priced model. LossBench does not fetch or verify live prices"
        ),
    )
    parser.add_argument(
        "--unmetered",
        action="store_true",
        help="real run against an endpoint that costs nothing: no spend ceiling",
    )
    parser.add_argument(
        "--metric-version",
        type=int,
        choices=(1, 2),
        default=METRIC_VERSION,
        help=(
            "scoring semantics to write: 1 replays historical total-loss artifacts; "
            "2 (default) is mean-loss-per-trial with the pass^k same-sample contract"
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="sampling temperature sent to the endpoint (default: 0.0)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="completion token cap sent with every call",
    )
    parser.add_argument(
        "--replay-completions",
        type=Path,
        default=None,
        metavar="COMPLETIONS_JSONL",
        help=(
            "re-score a real run from its completions.jsonl with zero calls; "
            "the output is labelled `replay` and is never H1 evidence"
        ),
    )
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        parser.error("--temperature must be a finite number >= 0")
    # n_tasks is split evenly across the domains. Validating here, before the
    # run directory or any partial output exists, because the integer division
    # in _evaluate_arm/_certificate used to round a non-divisible count down
    # silently while runconfig.json and the leaderboard went on recording the
    # requested number -- so the metadata said more tasks were scored than
    # ever were. Zero or negative counts crashed halfway through the floors,
    # after some arms had already been written to the ledger.
    if args.n_tasks < 1:
        parser.error("--n-tasks must be >= 1")
    if args.n_tasks % len(DOMAINS) != 0:
        lower = args.n_tasks - args.n_tasks % len(DOMAINS)
        upper = lower + len(DOMAINS)
        valid_nearby = [str(v) for v in (lower, upper) if v >= 1]
        parser.error(
            f"--n-tasks must be divisible by {len(DOMAINS)} so every domain gets "
            f"an equal share; got {args.n_tasks} (nearest valid: "
            f"{' or '.join(valid_nearby)})"
        )
    if args.trials < 1:
        parser.error("--trials must be >= 1")
    model_ids = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(MODEL_IDS)
    )
    clash = sorted(set(model_ids) & set(FLOOR_ARMS))
    if clash:
        parser.error(f"model ids collide with reserved floor arm names: {clash}")
    if args.replay_completions is not None:
        mode = RUNNER_REPLAY
    elif "LOSSBENCH_API_KEY" in os.environ:
        mode = RUNNER_REAL
    else:
        mode = RUNNER_STUB
    use_stub = mode == RUNNER_STUB
    runner_slug = mode
    recorded_runconfig = None
    recorded_harness: HarnessSelection | None = None
    recorded_prompt_version: int | None = None
    if mode == RUNNER_REPLAY:
        assert args.replay_completions is not None
        try:
            recorded_runconfig = _recorded_runconfig(args.replay_completions)
            recorded_harness = _recorded_harness_selection(args.replay_completions)
        except ValueError as exc:
            parser.error(str(exc))
        if recorded_runconfig is not None:
            recorded_steps = recorded_runconfig.get("max_steps")
            if (
                isinstance(recorded_steps, bool)
                or not isinstance(recorded_steps, int)
                or recorded_steps != args.max_steps
            ):
                parser.error(
                    "--max-steps must exactly match the integer max_steps in the "
                    f"runconfig beside completions ({recorded_steps!r}), "
                    f"got {args.max_steps!r}"
                )
        if args.harness is None:
            if recorded_harness is None:
                parser.error(
                    "under-stamped completions require an explicit "
                    "--harness legacy-frozen replay selection"
                )
            harness_selection = recorded_harness
        else:
            harness_selection = args.harness
            if recorded_harness is None and harness_selection != HARNESS_LEGACY_FROZEN:
                parser.error(
                    "under-stamped completions may be replayed only as "
                    "--harness legacy-frozen; oracle-free provenance cannot be assumed"
                )
            if (
                recorded_harness is not None
                and harness_selection != recorded_harness
            ):
                parser.error(
                    f"--harness {harness_selection} does not match the recorded "
                    f"harness {recorded_harness}"
                )
    else:
        harness_selection = args.harness or HARNESS_ORACLE_FREE
    if args.legacy_byte_reproduction:
        if harness_selection != HARNESS_LEGACY_FROZEN:
            parser.error("--legacy-byte-reproduction requires --harness legacy-frozen")
        if mode == RUNNER_REAL:
            parser.error("--legacy-byte-reproduction cannot be used for a new real run")
    elif harness_selection == HARNESS_LEGACY_FROZEN and mode != RUNNER_REPLAY:
        parser.error(
            "--harness legacy-frozen is restricted to --replay-completions or "
            "--legacy-byte-reproduction machinery validation"
        )
    regime_metadata = (
        None
        if args.legacy_byte_reproduction
        else run_metadata_for_selection(harness_selection, args.max_steps)
    )
    if regime_metadata is not None and tuple(regime_metadata) != REGIME_STAMP_KEYS:
        raise SystemExit("internal regime metadata does not match the stamped schema")
    try:
        prices = parse_prices(args.price)
        price_sources = parse_price_sources(args.price_source)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        cost_profile = load_cost_profile(args.cost_model)
    except ValueError as exc:
        parser.error(str(exc))
    if refusal := wholly_unsourced_cost_profile_refusal(
        cost_profile, theorem_control=args.cost_model == "flat"
    ):
        parser.error(f"refusing to start benchmark scoring: {refusal}")
    base_url = args.base_url or os.environ.get("LOSSBENCH_BASE_URL")
    replay = None
    replay_trial_seed_base: int | None = None
    recorded_cost_reporting = None
    if mode == RUNNER_REAL:
        refusals = real_run_refusals(
            model_ids,
            bool(args.models),
            prices,
            args.max_cost,
            args.unmetered,
            base_url,
            price_sources,
        )
        if refusals:
            parser.error("refusing to start a real run:\n  - " + "\n  - ".join(refusals))
    elif mode == RUNNER_REPLAY:
        if not args.models:
            parser.error("--replay-completions needs --models (the arms to re-score)")
        replay = ReplaySource(args.replay_completions)
        if recorded_harness is not None:
            expected_completion_regime = run_metadata_for_selection(
                recorded_harness, args.max_steps
            )
            mismatched_calls = _completion_regime_mismatches(
                replay, expected_completion_regime
            )
            if mismatched_calls:
                parser.error(
                    "completions rows have missing/mismatched regime provenance "
                    f"for the recorded harness; first keys {mismatched_calls[:3]}"
                )
        else:
            row_identity_keys = [
                key for key in REGIME_STAMP_KEYS if key != "max_steps"
            ]
            if any(
                any(key in record for key in row_identity_keys)
                for record in replay._records.values()
            ):
                parser.error(
                    "completions rows carry regime provenance but the sibling "
                    "runconfig does not; refusing to guess a consistent regime"
                )
        recorded_cost_reporting = _recorded_cost_reporting(args.replay_completions)
        if (
            isinstance(recorded_cost_reporting, dict)
            and recorded_cost_reporting.get("schema") == TOKEN_COST_SCHEMA
            and recorded_cost_reporting.get("basis") != "unmetered_endpoint"
            and args.unmetered
        ):
            parser.error(
                "--unmetered conflicts with the recorded priced cost provenance; "
                "a replay cannot silently reclassify endpoint token cost"
            )
        if recorded_cost_reporting is None and not args.unmetered:
            parser.error(
                "--replay-completions has no sibling runconfig.json cost provenance; "
                "replaying it would silently treat stored zero costs as priced. Replay "
                "the artifact directory, or pass --unmetered to attest that the "
                "recorded endpoint had zero direct token spend"
            )
        if recorded_runconfig is None:
            parser.error(
                "--replay-completions requires a sibling runconfig.json; "
                "bare completions have no exact prompt-version provenance"
            )
        try:
            recorded_prompt_version = _recorded_prompt_version(recorded_runconfig)
        except ValueError as exc:
            parser.error(str(exc))
        if provenance_stack is None:
            raise SystemExit("internal replay provenance stack is unavailable")
        provenance_stack.enter_context(pinned_prompt_version(recorded_prompt_version))
        absent = [m for m in model_ids if m not in replay.arms()]
        if absent or replay.problems:
            parser.error(
                f"cannot replay {args.replay_completions}: "
                f"arms not in the file {absent}; {replay.problems[:3]}"
            )
        try:
            replay_trial_seed_base = _recorded_trial_seed_base(replay, args.trials)
        except ValueError as exc:
            parser.error(f"cannot replay {args.replay_completions}: {exc}")
        prompt_errors = _replay_prompt_provenance_errors(replay, args.seed, args.n_tasks)
        if prompt_errors:
            raise SystemExit(
                "completions prompt provenance is malformed or mixed before replay; "
                "replay does not reproduce the recorded run: "
                + "; ".join(prompt_errors[:3])
            )
    preplayed_models: dict[str, tuple] = {}
    if mode == RUNNER_REPLAY:
        # Execute the replay once before the output directory exists. This is
        # not a second measurement and not inference: it is the same stored-
        # completion re-score, performed early so mixed/missing prompt or step
        # provenance is fail-closed before partial replay state can be written.
        # The returned trial objects are reused below rather than scored twice.
        assert replay is not None
        preflight_source = ReplaySource(args.replay_completions)
        for model_id in model_ids:
            preplayed_models[model_id] = _evaluate_model(
                model_id,
                args.seed,
                args.n_tasks,
                args.trials,
                mode,
                max_steps=args.max_steps,
                replay=preflight_source,
                trial_seed_base=replay_trial_seed_base,
                unmetered=args.unmetered,
                harness=harness_selection,
                record_provenance=regime_metadata,
            )
        if preflight_source.problems or preflight_source.unserved():
            raise SystemExit(
                "replay does not reproduce the recorded run before output: "
                f"{len(preflight_source.problems)} calls had no faithful record "
                f"({preflight_source.problems[:3]}), "
                f"{preflight_source.unserved()} recorded calls were never requested. "
                "Check --seed, --n-tasks, --trials, --max-steps and --models."
            )
    model_class: str | None
    if mode == RUNNER_REAL:
        model_class = (
            CLASS_LLM
            if regime_metadata is not None
            and regime_metadata["headline_eligible"] is True
            else CLASS_LLM_RETRY
        )
    else:
        model_class = CLASS_REPLAY if mode == RUNNER_REPLAY else None
    sampling: dict = {"max_tokens": args.max_tokens, "temperature": args.temperature}
    # Seconds-precision timestamp, not just a date: two invocations with the
    # same seed/max_steps on the same day must not collide on run_dir and
    # silently share (and re-append to) one workload.duckdb.
    run_stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%S")
    harness_slug = (
        ""
        if args.legacy_byte_reproduction
        else "-of" if harness_selection == HARNESS_ORACLE_FREE else "-legacy"
    )
    run_id = (
        f"{run_stamp}-{runner_slug}-seed{args.seed}-steps{args.max_steps}"
        f"{harness_slug}"
    )
    run_dir = args.out / run_id
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(
            f"run_dir {run_dir} already exists -- refusing to reuse/append to "
            "an existing run's artifacts and ledger. Re-run (the timestamp "
            "will differ) or remove the stale directory first."
        ) from None
    (run_dir / "model_cards").mkdir(exist_ok=True)

    # metric_mode remains the coarse historical pass-metric shape; the exact
    # harness/regime semantics live in the stamped task_regime/feedback fields.
    metric_mode = "single_shot" if args.max_steps == 1 else "retry_assisted"
    runconfig = {
        "run_id": run_id,
        "seed": args.seed,
        "runner": runner_slug,
        "model_ids": model_ids,
        "floor_arms": list(FLOOR_ARMS),
        "floor_train_seed": TRAIN_SEED,
        "trials": args.trials,
        "max_steps": args.max_steps,
        "metric_mode": metric_mode,
        **(regime_metadata or {}),
        **({"metric_version": args.metric_version} if args.metric_version >= 2 else {}),
        **(
            {"metric_contract": same_sample_metric_contract()}
            if args.metric_version >= 2
            else {}
        ),
        "n_tasks": args.n_tasks,
        "cost_model": args.cost_model,
        # D011: which prompt text the tasks carried (generate/prompt.py).
        "prompt_version": prompt_version(),
        # n_resamples is a minimum: it scales with the comparison family so
        # the Holm flag stays reachable; intervals.json records the count used.
        "bootstrap": {"min_n_resamples": DEFAULT_RESAMPLES, "seed": DEFAULT_SEED},
        **_provenance(),
    }
    cost_reporting = None
    if mode == RUNNER_REAL:
        cost_reporting = endpoint_cost_reporting(
            model_ids, prices, price_sources, args.unmetered
        )
    elif mode == RUNNER_REPLAY:
        if (
            recorded_cost_reporting is not None
            and recorded_cost_reporting.get("schema") == TOKEN_COST_SCHEMA
        ):
            cost_reporting = dict(recorded_cost_reporting)
        elif args.unmetered:
            cost_reporting = endpoint_cost_reporting(model_ids, {}, {}, True)
    use_token_cost_schema = cost_reporting is not None

    log = None
    if mode == RUNNER_REAL:
        log = CompletionLog(run_dir / COMPLETIONS_FILE)
        # What was asked of which endpoint. No credential is written: the
        # URL is stripped of userinfo and query, and the key never leaves
        # the environment. provider_model_ids and the completions hash are
        # filled in when the run ends (the file is rewritten below).
        runconfig["endpoint"] = {
            "base_url": _public_url(base_url),
            "requested_model_ids": {m: m for m in model_ids},
            "provider_model_ids": {},
            "temperature": args.temperature,
            "temperature_note": "pinned and sent on every request",
            "seed_base": args.seed,
            "trial_seed_rule": "trial t requests seed_base + t",
            "requested_trial_seeds": list(range(args.seed, args.seed + args.trials)),
            "seed_note": (
                "seed is a request parameter; some gateways ignore it, so this "
                "configuration is requested-deterministic, not guaranteed reproducible"
            ),
            "max_tokens": args.max_tokens,
            "prices_usd_per_1m_tokens": {
                m: {"prompt": prices[m][0], "completion": prices[m][1]}
                for m in model_ids
                if m in prices
            },
            "max_cost_usd": args.max_cost if args.max_cost > 0.0 else None,
            "unmetered": bool(args.unmetered),
            "cost_reporting": cost_reporting,
            "completions": {"file": COMPLETIONS_FILE, "status": "run in progress"},
        }
    elif mode == RUNNER_REPLAY:
        assert replay is not None
        runconfig["replay"] = {
            "completions_sha256": replay.sha256,
            **({"cost_reporting": cost_reporting} if cost_reporting is not None else {}),
            "n_records": len(replay),
            "recorded_trial_seed_base": replay_trial_seed_base,
            "recorded_trial_seeds": replay.trial_seeds(),
            "trial_seed_rule": (
                "lookup uses the seed values stored in the completions file; "
                "no endpoint seed is requested by a replay"
            ),
            **(
                {
                    "harness_selection": harness_selection,
                    "regime_note": (
                        "under-stamped frozen-harness evidence replayed in "
                        "explicit legacy mode"
                        if harness_selection == HARNESS_LEGACY_FROZEN
                        else "oracle-free recorded harness replay"
                    ),
                }
                if regime_metadata is not None
                else {}
            ),
            "note": (
                "re-score of stored completions; no endpoint was called and "
                "this directory is not a real-inference artifact"
            ),
        }
        if replay_trial_seed_base != args.seed:
            runconfig["replay"]["legacy_seed_note"] = (
                f"the frozen completions record trial seed base {replay_trial_seed_base}, "
                f"not the generation seed {args.seed}; replaying those bytes does not "
                "retroactively change what the original run requested"
            )
    (run_dir / "runconfig.json").write_text(json.dumps(runconfig, indent=2))

    tracker = BudgetTracker(args.max_cost) if mode == RUNNER_REAL else None
    ledger = AuditLedger(str(run_dir / "workload.duckdb"))

    model_rows: list[dict] = []
    floor_rows: list[dict] = []
    losses: dict[str, float] = {}
    ece_results: dict[str, dict] = {}
    arms: dict[str, tuple] = {}
    budget_abort_msg: str | None = None

    # Floors and ceiling first: key-free, deterministic, and scored on exactly
    # the suite, trials and max_steps the models get.
    for arm in FLOOR_ARMS:
        tasks, results, summary = _evaluate_arm(
            lambda domain, _tasks, arm=arm: make_floor_runner(arm, domain, TRAIN_SEED),
            args.seed,
            args.n_tasks,
            args.trials,
            args.max_steps,
            harness=harness_selection,
        )
        loss, raw_loss = _severity_weighted_loss_with_raw(
            tasks, results, args.trials, args.cost_model, args.metric_version
        )
        losses[arm] = round(loss, 4)
        ece_results[arm] = _calibration(results)
        arms[arm] = (tasks, results)
        floor_rows.append(
            _row(
                arm,
                summary,
                loss,
                ece_results[arm],
                args.max_steps,
                metric_version=args.metric_version,
                raw_loss=raw_loss,
                regime=regime_metadata,
            )
        )
        print(f"  [floor] {arm}: pass={summary['pass_at_1']:.4f} loss={loss:.4f}")

    for model_id in model_ids:
        try:
            if mode == RUNNER_REPLAY:
                tasks, results, summary = preplayed_models[model_id]
            else:
                tasks, results, summary = _evaluate_model(
                    model_id,
                    args.seed,
                    args.n_tasks,
                    args.trials,
                    mode,
                    max_steps=args.max_steps,
                    tracker=tracker,
                    base_url=base_url,
                    prices=prices,
                    sampling=sampling,
                    log=log,
                    replay=replay,
                    trial_seed_base=replay_trial_seed_base,
                    unmetered=args.unmetered,
                    harness=harness_selection,
                    record_provenance=regime_metadata,
                )
        except BudgetExceeded as exc:
            print(f"  ABORT before finishing {model_id}: {exc}")
            budget_abort_msg = (
                f"Run aborted by BudgetExceeded before {model_id} "
                f"({len(model_rows)} of {len(model_ids)} models completed): {exc}"
            )
            break
        for trial in results:
            for event in trial.events:
                ledger.append(event)
        loss, raw_loss = _severity_weighted_loss_with_raw(
            tasks, results, args.trials, args.cost_model, args.metric_version
        )
        losses[model_id] = round(loss, 4)
        ece_results[model_id] = _calibration(results)
        arms[model_id] = (tasks, results)
        row = _row(
            model_id,
            summary,
            loss,
            ece_results[model_id],
            args.max_steps,
            metric_version=args.metric_version,
            raw_loss=raw_loss,
            regime=regime_metadata,
        )
        if use_token_cost_schema:
            assert cost_reporting is not None
            model_rows.append(emit_token_cost_row(row, cost_reporting, len(tasks)))
        else:
            model_rows.append(row)
        card_sampling = runconfig.get("endpoint") if mode == RUNNER_REAL else None
        if mode == RUNNER_REPLAY and use_token_cost_schema:
            card_sampling = {"cost_reporting": cost_reporting}
        _write_model_card(
            run_dir / "model_cards" / f"{model_id}.md",
            model_id,
            summary,
            loss,
            use_stub,
            args.seed,
            args.max_steps,
            real_sampling=card_sampling,
            n_tasks=len(tasks),
            metric_version=args.metric_version,
            regime_metadata=regime_metadata,
        )
        print(f"  {model_id}: pass={summary['pass_at_1']:.3f} "
              f"pass^k={summary['pass_k']:.3f} parse={summary['parse_rate']:.3f} "
              f"err={summary['error_rate']:.3f} loss={loss:.4f}")

    # Sensitivity curves from what each arm actually got wrong, at the real
    # severity of each item (an earlier revision gave every model the same
    # synthetic i % 9 == 0 pattern, so all curves were identical).
    patterns = {
        arm_id: {
            "errors": [not r.success for r in results],
            "severities": [t.severity for t in tasks for _ in range(args.trials)],
        }
        for arm_id, (tasks, results) in arms.items()
    }
    if replay is not None and not preplayed_models and (replay.problems or replay.unserved()):
        # The harness records a runner exception as a provider failure, so an
        # unfaithful replay would otherwise be scored and written as a result.
        raise SystemExit(
            f"replay does not reproduce the recorded run: {len(replay.problems)} "
            f"calls had no faithful record ({replay.problems[:3]}), "
            f"{replay.unserved()} recorded calls were never requested. "
            "Check --seed, --n-tasks, --trials, --max-steps and --models."
        )
    if log is not None:
        assert tracker is not None
        runconfig["endpoint"]["provider_model_ids"] = {
            m: ids for m in model_ids if (ids := log.provider_models(m))
        }
        runconfig["endpoint"]["completions"] = {
            "file": COMPLETIONS_FILE,
            "sha256": log.sha256(),
            "n_calls": log.n_calls,
            "n_provider_errors": log.n_errors,
            "status": "complete" if budget_abort_msg is None else "budget-aborted",
        }
        runconfig["endpoint"]["completions"]["n_without_usage"] = log.n_without_usage
        runconfig["endpoint"]["spend_usd"] = tracker.spent
        # D007. spend_usd includes upper bounds for completions that came
        # back without token usage and for failed calls or attempts that may
        # have been billed. The metered part is the difference.
        runconfig["endpoint"]["spend_upper_bound_part_usd"] = tracker.spent_upper_bound
        runconfig["endpoint"]["n_completions_without_usage"] = tracker.n_unmetered_completions
        runconfig["endpoint"]["n_possibly_billed_failures"] = (
            tracker.n_possibly_billed_failures
        )
        runconfig["endpoint"]["spend_note"] = (
            "spend_usd is metered cost plus spend_upper_bound_part_usd; the "
            "bound is (prompt bytes + 64) prompt tokens and max_tokens "
            "completion tokens per unmetered or possibly billed call"
        )
        (run_dir / "runconfig.json").write_text(json.dumps(runconfig, indent=2))
    intervals = _paired_intervals(
        arms, args.trials, FLOOR_ARMS, use_stub,
        model_class=model_class, runner_label=runner_slug,
        metric_version=args.metric_version,
        regime_metadata=regime_metadata,
    )
    if regime_metadata is None:
        pass_header = "pass@1" if args.max_steps == 1 else "retry-assisted pass"
    else:
        pass_header = {
            "single_shot": "pass@1",
            "legacy_single_shot": "legacy first-call pass (not current pass@1 evidence)",
            "schema_recovery": "schema-recovery pass (not pass@1)",
            "legacy_oracle_contaminated_retry": (
                "oracle-contaminated retry pass (not pass@1)"
            ),
        }[regime_metadata["task_regime"]]
    loss_header = "Mean loss/trial" if args.metric_version >= 2 else "Loss"
    loss_diff_header = "mean-loss A-B" if args.metric_version >= 2 else "loss A-B"
    floor_section = {
        "id": "floors",
        "heading": "Floors and ceiling",
        "header": ("Arm", pass_header, loss_header, "ECE"),
        "rows": [
            (
                row["model_id"],
                f"{shown_pass:.4f}",
                f"{row['severity_weighted_loss']:.4f}",
                "not measured" if row["ece"] is None else f"{row['ece']:.4f}",
            )
            for row in floor_rows
            for shown_pass in [
                row["pass_at_1"]
                if (
                    regime_metadata is None
                    and args.max_steps == 1
                )
                or (
                    regime_metadata is not None
                    and regime_metadata["task_regime"]
                    in {"single_shot", "legacy_single_shot"}
                )
                else row["retry_assisted_pass"]
            ]
        ],
    }
    interval_section = {
        "id": "paired-intervals",
        "heading": (
            f"Paired intervals ({args.cost_model}; task bootstrap, "
            f"{intervals['n_resamples']} resamples, Holm-adjusted within family)"
        ),
        "header": (
            "A", "B", loss_diff_header, "95% CI", "err-rate A-B", "95% CI",
            "family", "p (Holm)", "separated", "rank-disagreement share",
        ),
        "rows": [
            (
                c["arm_a"],
                c["arm_b"],
                f"{c['loss_diff']:.4f}",
                _fmt_ci(c["loss_diff_ci"]),
                f"{c['error_rate_diff']:.4f}",
                _fmt_ci(c["error_rate_diff_ci"]),
                c["family"] or "none (stub arm)",
                "n/a" if c["loss_diff_p_holm"] is None else f"{c['loss_diff_p_holm']:.4f}",
                _fmt_separated(c),
                f"{c['rank_disagreement_share']:.4f}",
            )
            for c in intervals["comparisons"]
            if c["cost_model"] == args.cost_model
        ],
    }
    report, markdown = frontier_report(
        model_losses=losses,
        severities=[],
        model_error_patterns=patterns,
        ece_results=ece_results,
        honest_limits=_honest_limits(
            use_stub, args.max_steps, prompt_version(), regime_metadata
        )
        + _interval_notes(intervals),
        suite="finance-v1",
        cost_model=args.cost_model,
        extra_sections=[floor_section, interval_section],
        include_ranking_stability=args.metric_version >= 2,
        metric_version=args.metric_version,
        loss_denominator=args.trials if args.metric_version >= 2 else 1,
        regime_metadata=regime_metadata,
    )

    if use_token_cost_schema:
        # Reference arms are key-free local programs; they have no endpoint
        # token spend, so a zero cost cell for them would be accounting noise.
        floor_rows = [
            {k: v for k, v in row.items() if k != "total_cost"} for row in floor_rows
        ]
        assert cost_reporting is not None
        try:
            validate_token_cost_rows(
                model_rows,
                model_ids,
                cost_reporting,
                require_all_models=budget_abort_msg is None,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from None

    certificate = _certificate(
        args, use_stub, runner_slug, regime_metadata=regime_metadata
    )
    # partial is true for a stub run (always) OR a real run that a BudgetExceeded
    # abort cut short (model_rows has fewer entries than model_ids) -- either
    # way this is not a complete, final result and must not render as one.
    is_partial = use_stub or budget_abort_msg is not None or mode == RUNNER_REPLAY
    leaderboard_doc: dict = {
        "generated_at": report["metadata"]["generated_at"],
        "suite": "finance-v1",
        "cost_model": args.cost_model,
        "runner": runner_slug,
        "partial": is_partial,
        "seed": args.seed,
        "n_tasks": args.n_tasks,
        "trials": args.trials,
        "max_steps": args.max_steps,
        "metric_mode": metric_mode,
        **(regime_metadata or {}),
        **({"metric_version": args.metric_version} if args.metric_version >= 2 else {}),
        **(
            {"metric_contract": same_sample_metric_contract()}
            if args.metric_version >= 2
            else {}
        ),
        "models": model_rows,
        "floors": floor_rows,
        **({"cost_reporting": cost_reporting} if cost_reporting is not None else {}),
        "floors_note": (
            "Key-free reference arms scored on the same suite: modal_constant "
            "and blind_enumerator never read the input (chance floor); "
            "rule_oracle applies the published domain rules to the prompt's "
            "INPUT block (ceiling). They are measurements even in a stub run."
        ),
        "calibration": {
            arm_id: {k: v for k, v in entry.items() if k != "curve"}
            for arm_id, entry in ece_results.items()
        },
    }
    if use_stub:
        # The stub is gold-keyed, so every model scores perfectly — this file
        # is a pipeline smoke artifact, never a result. The leaderboard Space
        # renders this banner as a loud warning (see issue #2); the publish
        # gate stays closed until a real run replaces it (issue #23).
        leaderboard_doc["banner"] = STUB_BANNER
        leaderboard_doc["partial_note"] = "Stub pipeline smoke output, not a real run."
    elif budget_abort_msg is not None:
        leaderboard_doc["banner"] = "PARTIAL RUN — BUDGET-ABORTED"
        leaderboard_doc["partial_note"] = budget_abort_msg
    elif mode == RUNNER_REPLAY:
        leaderboard_doc["banner"] = "REPLAY OF STORED COMPLETIONS — NOT A NEW RUN"
        leaderboard_doc["partial_note"] = (
            "Re-scored from a completions file with zero calls. It checks that "
            "stored completions give the stored scores; cite the original run."
        )
    (run_dir / "leaderboard.json").write_text(json.dumps(leaderboard_doc, indent=2))
    (run_dir / "report.md").write_text(markdown)
    (run_dir / "intervals.json").write_text(json.dumps(intervals, indent=2))
    (run_dir / "contamination_certificate.json").write_text(
        json.dumps(certificate, indent=2)
    )
    if mode == RUNNER_REAL:
        # A real artifact is not re-derivable. Seal the file set the run itself
        # wrote; later annexes (server_calls.jsonl/full_run.log/h1_validity...)
        # must be followed by an explicit manifest rewrite before commit.
        write_manifest(run_dir)

    print(f"artifacts written to {run_dir}/")
    print(f"  run_id                        {run_id}")
    print(f"  leaderboard.json              {len(model_rows)} models, {len(floor_rows)} floors")
    print(f"  intervals.json                {intervals['n_comparisons']} comparisons")
    print(f"  report.md                     {len(markdown.splitlines())} lines")
    print(f"  contamination certificate:    valid={certificate['valid']}")
    print(f"  ledger verify:                {ledger.verify()}")
    if tracker is not None:
        print(f"  spend:                        ${tracker.spent:.4f}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run the CLI with replay provenance pinned for the whole implementation.

    The ExitStack is entered inside argument validation only after the sibling
    runconfig's prompt version has been exactly validated. It is unwound even
    when argparse or a later fail-closed check raises SystemExit, so a replay
    cannot leak its historical prompt pin into the caller's process.
    """
    with ExitStack() as provenance_stack:
        _main_impl(argv, provenance_stack=provenance_stack)
