"""OpenAI-compatible chat completions runner with cost tracking."""

from __future__ import annotations

import os
import time
from typing import cast

import openai

from lossbench.runners.base import (
    POSSIBLE_CHARGE_ATTR,
    RETRYABLE_ATTR,
    CompletedCallError,
    RunnerResult,
    compute_cost,
)

FORWARDED_PARAMS = ("reasoning_effort", "temperature", "top_p", "max_tokens", "seed")

# Some OpenAI-compatible gateways reject the default SDK user agent. Sending
# an explicit one is harmless elsewhere and avoids a 403 on those.
DEFAULT_HEADERS = {"User-Agent": "lossbench/0.1"}

# Reasoning models spend the token budget on the reasoning trace before
# emitting the answer; too small a cap returns empty content.
DEFAULT_MAX_TOKENS = 2000

# Reasoning models on a shared gateway routinely exceed 60s per call.
DEFAULT_TIMEOUT_SECONDS = 180.0

# The SDK's own retry loop is off; see OpenAICompatRunner.__init__.
SDK_MAX_RETRIES = 0

# Allowance for chat-template tokens in the prompt-token upper bound.
TEMPLATE_TOKEN_ALLOWANCE = 64
# HTTP statuses worth a second attempt. Every other 4xx is a rejection that a
# retry repeats (bad request, bad key, unknown model).
RETRYABLE_STATUSES = frozenset({408, 409, 429})


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def is_retryable(exc: BaseException) -> bool:
    """Transient failure? No status (timeout, connection) or 408/409/429/5xx."""
    code = _status_code(exc)
    return code is None or code >= 500 or code in RETRYABLE_STATUSES


def may_have_been_billed(exc: BaseException) -> bool:
    """Could the provider have generated tokens before this call failed?

    A 4xx is a rejection before generation and is treated as not billed.
    Anything else (a timeout, a dropped connection, a 5xx) is treated as
    possibly billed, because the client cannot tell.
    """
    code = _status_code(exc)
    return code is None or code >= 500


class OpenAICompatRunner:
    """Calls any OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(
        self,
        *,
        model_id: str,
        api_key_env: str,
        base_url: str | None = None,
        cost_per_1k_in: float = 0.0,
        cost_per_1k_out: float = 0.0,
        name: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        **params: object,
    ) -> None:
        self.name = name or model_id
        self._model_id = model_id
        self._cost_per_1k_in = cost_per_1k_in
        self._cost_per_1k_out = cost_per_1k_out
        self._params = params
        self._timeout = timeout
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing API key: environment variable {api_key_env!r} is not set")
        # max_retries=0: the SDK otherwise sends a failed request up to three
        # times by itself (openai.DEFAULT_MAX_RETRIES is 2) inside every
        # RetryingRunner attempt, so one failing call became nine requests of
        # which three were charged. One decide() is one HTTP request; the
        # only retry loop is RetryingRunner's (docs/DECISIONS.md D008).
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers=DEFAULT_HEADERS,
            max_retries=SDK_MAX_RETRIES,
        )

    def decide(self, prompt: str, **params) -> RunnerResult:
        """Send the prompt to the endpoint and return the priced response."""
        merged = {"max_tokens": DEFAULT_MAX_TOKENS, **self._params, **params}
        forwarded = {k: v for k, v in merged.items() if k in FORWARDED_PARAMS}
        messages = [{"role": "user", "content": prompt}]
        # What this call can cost at most: a token is at least one byte, and
        # the completion is capped at max_tokens. Charged when the real
        # figure is unknown (no usage, or a failure that may have been billed).
        bound_usage = {
            "prompt_tokens": len(prompt.encode("utf-8")) + TEMPLATE_TOKEN_ALLOWANCE,
            "completion_tokens": int(merged.get("max_tokens") or DEFAULT_MAX_TOKENS),
        }
        upper_bound = compute_cost(bound_usage, self._cost_per_1k_in, self._cost_per_1k_out)
        start = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self._model_id,
                messages=cast("list[openai.types.chat.ChatCompletionMessageParam]", messages),
                timeout=self._timeout,
                **forwarded,
            )
        except Exception as exc:
            setattr(exc, RETRYABLE_ATTR, is_retryable(exc))
            setattr(
                exc, POSSIBLE_CHARGE_ATTR, upper_bound if may_have_been_billed(exc) else 0.0
            )
            raise
        latency_ms = (time.perf_counter() - start) * 1000.0
        try:
            text = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            # The call returned and was presumably billed; it is not retried.
            error = CompletedCallError(
                f"response has no choices[0].message.content ({type(exc).__name__})"
            )
            setattr(error, RETRYABLE_ATTR, False)
            setattr(error, POSSIBLE_CHARGE_ATTR, upper_bound)
            raise error from exc
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        usage_reported = isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
        if usage_reported:
            token_usage = {
                "prompt_tokens": cast(int, prompt_tokens),
                "completion_tokens": cast(int, completion_tokens),
            }
            cost = compute_cost(token_usage, self._cost_per_1k_in, self._cost_per_1k_out)
        else:
            # A completion without usage is kept, never retried, and charged
            # at the upper bound so a spend ceiling still fires.
            token_usage = {}
            cost = upper_bound
        raw = {"text": text, "usage": token_usage}
        try:
            raw = response.model_dump()
        except AttributeError:
            pass
        return RunnerResult(
            text=text,
            model_id=self._model_id,
            latency_ms=latency_ms,
            token_usage=token_usage,
            cost=cost,
            raw=raw,
            usage_reported=usage_reported,
        )
