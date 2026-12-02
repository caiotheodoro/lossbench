"""The policy decision function: PolicyEngine.apply rules in fixed order."""

from __future__ import annotations

from lossbench.decision import bayes_route
from lossbench.policy.escalation import (
    REASON_EXPECTED_LOSS,
    REASON_UNKNOWN_RISK,
    escalation_verdict,
)
from lossbench.schema import (
    CostProfile,
    DecisionKind,
    DecisionRequest,
    DecisionResponse,
    PolicyBundle,
    Severity,
    p_error_or_none,
)


class PolicyEngine:
    """Deterministic decision point applying a PolicyBundle over a CostProfile."""

    def __init__(self, bundle: PolicyBundle, cost_profile: CostProfile) -> None:
        self.bundle = bundle
        self.cost_profile = cost_profile

    def decide(self, request: DecisionRequest) -> DecisionResponse:
        """Apply policy rules in order: deny, allowlist, escalate, route, allow.

        Rule order: 1) DENY if proposed_action['tool'] is in bundle.deny;
        2) DENY if the tool is absent from a non-empty allowlist;
        3) ESCALATE if calibrated_p >= escalation_threshold OR if the
        expected loss of auto-approving exceeds the review cost
        (Bayes guard: p̂·K(σ) > escalate_cost — the severity-aware rule from
        the formal model; the threshold alone is severity-blind and would
        approve a CRITICAL case at low p); 4) ROUTE via bayes_route over
        request.available_models using bundle.model_tiers as model_cost
        (fall back to the first available model when tiers are empty);
        5) ALLOW otherwise. calibrated_p is P(error), normalised by
        ``p_error_or_none``: absent, NaN, infinite, boolean or out-of-range
        all mean "no estimate". Then the risk is unknown: HIGH and CRITICAL
        cases are escalated (step 2b, fail-safe) and LOW/MEDIUM cases
        proceed as if p = 0. requires_human is True iff ESCALATE.
        expected_loss = calibrated_p * cost_profile.cost(severity) where
        severity comes from request.trajectory_state['severity'] (case-
        insensitive). A severity that is present but unrecognised (``None``,
        ``"SEV1"``, a number) is escalated to a human after the deny rules
        (fail closed). Only a request with no severity key is LOW.

        Step 3 (and 2b) is ``policy.escalation.escalation_verdict``, the
        same function ReplayLab and fit_escalation_threshold call, so a
        threshold is fitted, replayed and run under one rule.
        """
        raw_p = p_error_or_none(request.risk_features.get("calibrated_p"))
        risk_unknown = raw_p is None
        calibrated_p = 0.0 if risk_unknown else raw_p
        severity = self._severity(request)
        unknown_severity = severity is None
        if unknown_severity:
            # Priced at the worst band so the figure on a DENY is an upper
            # bound; the request itself is escalated below, never routed.
            severity = Severity.CRITICAL
        k = self.cost_profile.cost(severity)
        expected_loss = calibrated_p * k
        tool = request.proposed_action.get("tool")
        if tool in self.bundle.deny:
            return self._respond(
                DecisionKind.DENY,
                request,
                expected_loss=expected_loss,
                rationale=f"denied: tool '{tool}' is on the deny list",
            )
        if self.bundle.allowlist and tool not in self.bundle.allowlist:
            return self._respond(
                DecisionKind.DENY,
                request,
                expected_loss=expected_loss,
                rationale=f"denied: tool '{tool}' is not on the allowlist",
            )
        if unknown_severity:
            # Fail closed: a supplied but unrecognised severity is not LOW.
            # Defaulting it to LOW routed a mislabelled CRITICAL case with no
            # human (round-0 audit).
            return self._respond(
                DecisionKind.ESCALATE,
                request,
                requires_human=True,
                expected_loss=None,
                rationale=(
                    "escalated: trajectory_state['severity'] is not one of "
                    f"{[s.value for s in Severity]} (got "
                    f"{request.trajectory_state.get('severity')!r}); unknown severity "
                    "is not LOW"
                ),
            )
        verdict = escalation_verdict(
            raw_p, severity, self.bundle.escalation_threshold, self.cost_profile
        )
        if verdict.reason == REASON_UNKNOWN_RISK:
            # Fail-safe: an absent P(error) is unknown risk, not zero risk.
            # Treating it as 0.0 would auto-approve exactly the cases the
            # controller knows least about, at the severities that cost most.
            return self._respond(
                DecisionKind.ESCALATE,
                request,
                requires_human=True,
                expected_loss=None,
                rationale=(
                    "escalated: no calibrated_p supplied for a "
                    f"{severity.value} case (unknown risk is not zero risk)"
                ),
            )
        if verdict.escalate:
            reason = (
                "escalated: expected loss exceeds review cost"
                if verdict.reason == REASON_EXPECTED_LOSS
                else "escalated: calibrated_p at or above escalation_threshold"
            )
            return self._respond(
                DecisionKind.ESCALATE,
                request,
                requires_human=True,
                expected_loss=expected_loss,
                rationale=reason,
            )
        tiers = {
            model: cost
            for model, cost in self.bundle.model_tiers.items()
            if model in request.available_models
        }
        if tiers:
            p_error = self._risk_by_tier(calibrated_p, tiers)
            best_model, routed_loss = bayes_route(p_error, severity, self.cost_profile, tiers)
            return self._respond(
                DecisionKind.ROUTE,
                request,
                selected_model=best_model,
                expected_loss=round(routed_loss, 4),
                rationale=(
                    f"routed to '{best_model}' by expected loss "
                    "(tiers are risk-scaled costs, not prices)"
                ),
            )
        if request.available_models:
            return self._respond(
                DecisionKind.ROUTE,
                request,
                selected_model=request.available_models[0],
                expected_loss=expected_loss,
                rationale="routed to the first available model",
            )
        return self._respond(
            DecisionKind.ALLOW,
            request,
            expected_loss=expected_loss,
            rationale="allowed: no policy rule applies",
        )

    def _severity(self, request: DecisionRequest) -> Severity | None:
        """The request's severity band, or None when it cannot be read.

        A string is matched after stripping and upper-casing, so
        ``"critical"`` is CRITICAL. Anything else (``None``, a
        non-string, an unknown label such as ``"SEV1"``) is None, and
        ``decide`` escalates it. Only a request with no ``severity`` key at
        all is LOW.
        """
        if "severity" not in request.trajectory_state:
            # An un-annotated request is LOW by documented default (the
            # adapters send none for plain calls). A caller that knows the
            # severity must send it; a value that is present but unreadable
            # is never downgraded to this default.
            return Severity.LOW
        raw = request.trajectory_state["severity"]
        if isinstance(raw, Severity):
            return raw
        if not isinstance(raw, str):
            return None
        try:
            return Severity(raw.strip().upper())
        except ValueError:
            return None

    def _risk_by_tier(self, calibrated_p: float, tiers: dict[str, float]) -> dict[str, float]:
        min_cost = min(tiers.values())
        return {
            model: calibrated_p * (min_cost / cost) if cost > 0 else calibrated_p
            for model, cost in tiers.items()
        }

    def _respond(
        self,
        decision: DecisionKind,
        request: DecisionRequest,
        *,
        rationale: str,
        selected_model: str | None = None,
        requires_human: bool = False,
        expected_loss: float | None = None,
    ) -> DecisionResponse:
        return DecisionResponse(
            decision=decision,
            selected_model=selected_model,
            requires_human=requires_human,
            expected_loss=expected_loss,
            rationale=rationale,
            policy_ref=request.policy_ref,
        )
