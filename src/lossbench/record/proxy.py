"""Minimal OpenAI-compatible proxy mode that records decisions."""

from __future__ import annotations

import hashlib
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from openai import OpenAI

from lossbench.record.recorder import TrajectoryRecorder
from lossbench.schema import DecisionEvent, DecisionKind


def run_proxy(
    prompt: str,
    *,
    base_url: str,
    model_id: str,
    api_key: str,
    recorder: TrajectoryRecorder,
    trajectory_id: str,
    task_id: str,
    policy_id: str,
    cost_model_id: str,
) -> tuple[dict[str, Any], str]:
    """Make one OpenAI-compatible chat request and record the decision.

    A DecisionEvent with decision ALLOW is recorded when the response
    succeeds; ABSTAIN is recorded on timeout or HTTP errors. The prompt is
    hashed with SHA-256 into prompt_hash and input_snapshot_hash, and token
    counts are copied from provider usage only when both values are genuine
    non-negative integers; otherwise token_usage is empty rather than
    fabricated. Returns (event.model_dump(), response_text). Raises
    RuntimeError when the API call fails and no recorder is attached.
    """
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    started = time.perf_counter()
    try:
        client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            timeout=60,
        )
        text = response.choices[0].message.content or ""
        decision = DecisionKind.ALLOW
        try:
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            exact_usage = (
                isinstance(prompt_tokens, int)
                and not isinstance(prompt_tokens, bool)
                and prompt_tokens >= 0
                and isinstance(completion_tokens, int)
                and not isinstance(completion_tokens, bool)
                and completion_tokens >= 0
            )
            token_usage = (
                {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
                if exact_usage
                else {}
            )
        except Exception:
            token_usage = {}
    except Exception as exc:
        if recorder is None:
            raise RuntimeError("proxy API call failed and no recorder is attached") from exc
        text = ""
        decision = DecisionKind.ABSTAIN
        token_usage = {}
    latency_ms = (time.perf_counter() - started) * 1000.0
    event = DecisionEvent(
        event_id=uuid.uuid4().hex,
        trace_id=uuid.uuid4().hex,
        trajectory_id=trajectory_id,
        task_id=task_id,
        timestamp=datetime.now(UTC),
        input_snapshot_hash=prompt_hash,
        prompt_hash=prompt_hash,
        model_id=model_id,
        token_usage=token_usage,
        latency_ms=latency_ms,
        decision=decision,
        policy_id=policy_id,
        cost_model_id=cost_model_id,
    )
    if recorder is not None:
        recorder.record_decision(event)
    return event.model_dump(), text
