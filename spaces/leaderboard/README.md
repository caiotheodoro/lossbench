# LossBench Leaderboard — Hugging Face Space (P3.1)

Gradio Space that renders the LossBench leaderboard from a **static JSON**
artifact — no live database, fully deterministic. For metric-version-2 inputs it
shows the same-sample headline pair: mean severity-weighted loss per trial and
pass^k reliability. It also shows ECE, escalation counts, the cost-sensitivity
crossover summary, and honest limits from the frontier report. Mean endpoint
token cost per task appears only for a complete schema-backed sourced priced
cost column; it is never severity-weighted operational loss. Legacy,
incomplete, or unmetered cost data suppresses the cost column rather than
rendering unavailable prices as zero.

## Files

| File | Purpose |
|---|---|
| `leaderboard.py` | Pure logic: `LeaderboardRow`, `load_leaderboard`, `render_table`, `crossover_summary` |
| `app.py` | Thin Gradio UI: `demo()` builds the Blocks; the `__main__` block launches it |
| `sample_leaderboard.json` | **Synthetic demo fixture** — invented `demo-model-a/b/c` numbers, carries a `banner: "SYNTHETIC DEMO DATA"` the UI renders as a loud warning. Never a real result, never a silent fallback. |

## Publish gate

Updated 2026-12-05: the real full run now exists
(`artifacts/2026-12-05T003713-openai_compat-seed7-steps1/`, non-partial,
`runner: openai_compat`), so the data-side gate this section described is
satisfied. The Space still stays **unpublished** for the external reason
recorded in `packaging/hf/README.md`: publishing needs a Hugging Face write
token for the `caiotheodoro` account, which no automation environment holds.
The earlier text of this section said the committed leaderboard was only the
stub pipeline smoke output (gold-keyed, every model perfect by construction)
and that the publish gate stayed closed until a real run existed; that
condition is now met, and no live publication is claimed here.

## Leaderboard JSON format

```json
{
  "metric_version": 2,
  "trials": 2,
  "metric_contract": {
    "schema": "lossbench-same-sample-metrics-v1",
    "trial_set": "all_scored_trials",
    "headline_accuracy_metric": "pass_k",
    "headline_loss_metric": "severity_weighted_loss_mean_per_trial",
    "pass_at_1_use": "secondary_descriptive_only_never_divergence_claim",
    "raw_sum_field": "severity_weighted_loss_raw_sum",
    "raw_sum_use": "secondary_provenance_only_not_headline_not_cross_run_comparable"
  },
  "models": [
    {"model_id": "demo-model-a", "severity_weighted_loss": 0.42,
     "severity_weighted_loss_mean_per_trial": 0.42,
     "severity_weighted_loss_raw_sum": 0.84,
     "pass_k": 0.87, "ece": 0.031, "escalated": 14},
    {"model_id": "demo-model-b", "severity_weighted_loss": 1.6,
     "severity_weighted_loss_mean_per_trial": 1.6,
     "severity_weighted_loss_raw_sum": 3.2, "escalated": 21}
  ],
  "sensitivities": {
    "demo-model-a": [{"ratio": 1.0, "loss": 0.42}, {"ratio": 10.0, "loss": 4.02}]
  },
  "honest_limits": ["Rankings depend on the severity-cost regime."],
  "banner": "SYNTHETIC DEMO DATA"
}
```

- `models` is required; `model_id` and a loss key are required per entry. For
  metric-version-2 inputs the explicit headline key is
  `severity_weighted_loss_mean_per_trial`; `severity_weighted_loss` is the
  compatibility alias emitted by `scripts/full_run.py`, and
  `severity_weighted_loss_raw_sum` is secondary arithmetic provenance rather
  than a headline metric. The loader validates the fixed-shape contract metadata
  (unknown keys are malformed) and the mean/raw/trial arithmetic. It cannot
  reconstruct trial-level matrix coverage from aggregate rows; that fail-closed
  gate belongs to the metric-version-2 writer before paired comparisons.
  Historical version-1 artifacts keep their frozen
  undivided-sum semantics, and the legacy `loss` alias is still read.
- `mean_token_cost_usd_per_task` is optional token/API spend normalized per
  task under the run's trial configuration, not operational loss or local
  compute cost. `load_leaderboard` is the sole schema/provenance validation
  boundary for Space JSON: it requires strict JSON (Python's `NaN`/`Infinity`
  extensions are malformed) and requires every numeric token cost to be an
  actual finite nonnegative JSON number, never a boolean or numeric string.
  It is displayed only when every model row carries it and `cost_reporting`
  supplies valid offline source/date provenance. Immutable legacy `total_cost`
  fields are suppressed rather than copied or rendered as zero/free/per-task
  prices, unmetered endpoints are N/A rather than free, and absent or
  incomplete cost data suppresses the column. `render_table` is a pure renderer
  for already validated rows; directly constructed rows are unvalidated
  renderer-test input, not schema-valid evidence. The synthetic fixture omits
  the field rather than inventing a price.
- Regime provenance uses `lossbench-run-regime-v1`. A stamped current
  measurement must exactly match oracle-free single-shot metadata on the
  document and every model/floor row: exact integer `max_steps=1`, harness
  id/revision/version, `task_regime`, `feedback_scope`, `oracle_feedback`,
  and pass@1/headline eligibility. Partial, mismatched, boolean/float-typed,
  retry-assisted, schema-recovery, oracle-feedback, or explicit legacy stamps
  fail closed. Completely under-stamped pre-regime artifacts remain loadable
  only as explicitly labelled legacy under-stamped rows, not newly stamped
  measurements; the rendered table carries Regime and pass@1-status columns.
- `banner` is optional; when present the UI renders it as a loud warning that
  the data is not a real result.
- `sensitivities` and `honest_limits` are optional and come straight from the
  frontier report; see `src/lossbench/report/frontier.py`
  (`frontier_report(...)` returns `{"losses", "sensitivities", "calibration",
  "deferral", "honest_limits"}`) — map `losses` to `models` entries and embed
  the report's `sensitivities`/`honest_limits` verbatim.

## Run locally

```bash
uv run python spaces/leaderboard/app.py
```

## Publish to Hugging Face

1. `huggingface-cli login`
2. Create the Space only after the owner-level publication/namespace decision:
   `huggingface-cli repo create lossbench-leaderboard --type space` (or create
   it on the Hub and select **Gradio** as the SDK).
3. Push these three files plus a Space `README.md` (`sdk: gradio`,
   `sdk_version: 6.x`) to the explicitly chosen owner namespace. Replace
   `<owner>` below; the repository does not claim that a live leaderboard Space
   already exists:

```bash
huggingface-cli upload <owner>/lossbench-leaderboard spaces/leaderboard . .
```

4. Upload the release leaderboard JSON (produced from `frontier_report`) to
   the Space's files so visitors can load it, or push it to the dataset repo
   (see below) and reference the raw URL.

## Wiring: dataset repo, eval.yaml, .eval_results

The leaderboard exists to surface results gathered through the HF Community
Evals flow: models registered against the LossBench dataset get scored and the
`severity_weighted_loss` metric lands on their model cards via `.eval_results`.
See **`packaging/hf/README.md`** for the full procedure:

- dataset repo `caiotheodoro/lossbench-finance-v1` with `data/eval.jsonl`
  and `results/leaderboard.json`; `eval.yaml` (Community Evals
  registration) is not currently shipped — see `packaging/hf/README.md` for
  the blocker;
- `.eval_results` on each model card, produced by the community eval runner
  (verifier-as-oracle, pass^k, severity-weighted loss across a cost-ratio
  range);
- export a run's results into this Space's JSON (`{"models": [...]}` with
  `sensitivities` + `honest_limits`) and re-upload to refresh the leaderboard.
