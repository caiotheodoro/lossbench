"""Persist every completion of a paid run, and replay a run from that file.

A real-inference artifact cannot be regenerated without paying again, so the
only way to re-check its scores is to keep what the endpoint returned.
``RecordingRunner`` appends one JSON line per call to ``completions.jsonl``:
the arm, the task id, the trial seed, the step, the SHA-256 of the prompt that
was sent, the completion text exactly as returned (``null`` when the provider
returned no content), the model id the PROVIDER reported, the finish reason,
token usage, whether the provider reported usage, and cost. A call that
failed after its retries is recorded with ``error`` set, no text, and the
upper bound on what it may have been billed.

``ReplayRunner`` serves those lines back in place of the endpoint, so
``scripts/full_run.py --replay-completions`` re-scores a run with zero calls.
A replayed run is labelled ``replay`` everywhere and is never H1 evidence on
its own: it shows that the stored completions produce the stored scores.

Nothing here repairs a completion. What was returned is what is stored.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from lossbench.runners.base import ModelRunner, RunnerResult, possible_charge
from lossbench.util.strict_json import strict_json_loads

COMPLETIONS_FILE = "completions.jsonl"

_COMPLETION_REGIME_KEYS = (
    "regime_schema",
    "harness_id",
    "harness_revision",
    "harness_version",
    "max_steps",
    "task_regime",
    "feedback_scope",
    "oracle_feedback",
    "pass1_eligible",
    "headline_eligible",
    "measurement_status",
)


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _key(arm: str, task_id: Any, seed: Any, step: Any) -> tuple:
    return (arm, task_id, seed, step)


class CompletionLog:
    """Append-only JSONL log of calls, shared by every arm of one run."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.touch()
        self.n_calls = 0
        self.n_errors = 0
        self.n_without_usage = 0
        self._provider_models: dict[str, set[str]] = {}

    def append(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self.n_calls += 1
        if record.get("error") is None and record.get("usage_reported") is False:
            self.n_without_usage += 1
        if record.get("error") is not None:
            self.n_errors += 1
        elif record.get("provider_model"):
            self._provider_models.setdefault(record["arm"], set()).add(record["provider_model"])

    def provider_models(self, arm: str) -> list[str]:
        """Model ids the provider reported for this arm's completions."""
        return sorted(self._provider_models.get(arm, ()))

    def sha256(self) -> str:
        return file_sha256(self.path)


class RecordingRunner:
    """Runner wrapper that writes each call's outcome to a CompletionLog."""

    def __init__(
        self,
        runner: ModelRunner,
        log: CompletionLog,
        record_provenance: dict[str, Any] | None = None,
    ) -> None:
        self._runner = runner
        self._log = log
        self._record_provenance = dict(record_provenance or {})

    @property
    def name(self) -> str:
        return self._runner.name

    def decide(self, prompt: str, **params) -> RunnerResult:
        base = {
            "arm": self.name,
            "task_id": params.get("task_id"),
            "seed": params.get("seed"),
            "step": params.get("step"),
            "prompt_sha256": prompt_sha256(prompt),
            **{
                key: params[key]
                for key in _COMPLETION_REGIME_KEYS
                if key in params
            },
            **self._record_provenance,
        }
        try:
            result = self._runner.decide(prompt, **params)
        except Exception as exc:
            self._log.append(
                {
                    **base,
                    "error": f"{type(exc).__name__}: {exc}"[:500],
                    "text": None,
                    "possible_charge": possible_charge(exc),
                }
            )
            raise
        raw = result.raw if isinstance(result.raw, dict) else {}
        choices = raw.get("choices") or [{}]
        first = choices[0] if isinstance(choices[0], dict) else {}
        self._log.append(
            {
                **base,
                "error": None,
                "text": result.text if isinstance(result.text, str) else None,
                "text_was_string": isinstance(result.text, str),
                "provider_model": raw.get("model"),
                "finish_reason": first.get("finish_reason"),
                "token_usage": dict(result.token_usage or {}),
                "usage_reported": bool(result.usage_reported),
                "cost": result.cost,
                "failed_attempt_charge": result.failed_attempt_charge,
            }
        )
        return result


class ReplayedProviderError(RuntimeError):
    """The recorded call failed at the provider; replay fails it the same way."""


class ReplaySource:
    """Recorded calls, indexed by (arm, task id, seed, step).

    ``problems`` collects every request the file cannot answer faithfully
    (no record, or a record for a different prompt). The harness swallows
    runner exceptions as provider failures, so the caller must check
    ``problems`` after the run and refuse to write a result if it is not
    empty.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.sha256 = file_sha256(self.path)
        self._records: dict[tuple, dict] = {}
        self.problems: list[str] = []
        self.served = 0
        for line_no, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = strict_json_loads(line)
            key = _key(record["arm"], record["task_id"], record["seed"], record["step"])
            if key in self._records:
                self.problems.append(f"line {line_no}: duplicate record for {key}")
            self._records[key] = record

    def __len__(self) -> int:
        return len(self._records)

    def arms(self) -> list[str]:
        return sorted({key[0] for key in self._records})

    def trial_seeds(self) -> list[int]:
        """Distinct trial seeds the file recorded, sorted.

        These are lookup keys from frozen evidence, never a claim about what
        a future endpoint run will honor.
        """
        return sorted({key[2] for key in self._records})

    def lookup(self, arm: str, prompt: str, params: dict) -> dict | None:
        key = _key(arm, params.get("task_id"), params.get("seed"), params.get("step"))
        record = self._records.get(key)
        if record is None:
            self.problems.append(f"no recorded call for {key}")
            return None
        if record["prompt_sha256"] != prompt_sha256(prompt):
            self.problems.append(f"recorded call for {key} was made with a different prompt")
            return None
        self.served += 1
        return record

    def unserved(self) -> int:
        return len(self._records) - self.served


class ReplayRunner:
    """Serve one arm's recorded completions instead of calling an endpoint."""

    def __init__(self, name: str, source: ReplaySource) -> None:
        self.name = name
        self._source = source

    def decide(self, prompt: str, **params) -> RunnerResult:
        record = self._source.lookup(self.name, prompt, params)
        if record is None:
            raise ReplayedProviderError("no faithful record for this call")
        if record.get("error") is not None:
            raise ReplayedProviderError(record["error"])
        text = record["text"] if record.get("text_was_string", True) else None
        return RunnerResult(
            text=text,
            model_id=self.name,
            latency_ms=0.0,
            token_usage=dict(record.get("token_usage") or {}),
            cost=float(record.get("cost") or 0.0),
            raw={"model": record.get("provider_model")},
            usage_reported=bool(record.get("usage_reported", True)),
        )


__all__ = [
    "COMPLETIONS_FILE",
    "CompletionLog",
    "RecordingRunner",
    "ReplayRunner",
    "ReplaySource",
    "ReplayedProviderError",
    "file_sha256",
    "prompt_sha256",
]
