"""FastAPI application factory for the multitenant decision HTTP service."""

from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from lossbench.ledger.store import AuditLedger
from lossbench.policy import PolicyEngine
from lossbench.schema import DecisionEvent, DecisionRequest, DecisionResponse
from lossbench.server.auth import (
    BearerAuthenticationError,
    ControlPlanePrincipal,
    TenantAuthenticator,
    parse_bearer_authorization,
)
from lossbench.server.store import TenantConfig, TenantStore


class _DecideBody(BaseModel):
    tenant_id: str
    request: DecisionRequest


def create_app(
    store: TenantStore,
    ledger: AuditLedger | None = None,
    authenticator: TenantAuthenticator | None = None,
    *,
    health_public: bool = True,
) -> FastAPI:
    """Build the FastAPI app with constructor-injected tenant authentication.

    Every tenant surface fails closed when no authenticator is injected, when
    the bearer header is absent or malformed, and when the authenticated
    principal does not match the requested tenant. ``health_public`` explicitly
    selects whether liveness is unauthenticated (the default) or requires any
    valid tenant credential. This is a service-boundary correction only, not
    production-security evidence.
    """

    app = FastAPI(title="lossbench-server")

    def _validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": "invalid request"})

    def _exception_handler(request: Request, exc: Exception) -> JSONResponse:
        if not isinstance(exc, RequestValidationError):
            raise TypeError("wrong exception type routed to validation handler")
        return _validation_error_handler(request, exc)

    app.add_exception_handler(RequestValidationError, _exception_handler)

    def _authenticate(request: Request) -> ControlPlanePrincipal:
        if authenticator is None:
            raise HTTPException(status_code=401, detail="authentication required")
        authorization_headers = request.headers.getlist("authorization")
        header: str | None
        if len(authorization_headers) == 1:
            header = authorization_headers[0]
        elif not authorization_headers:
            header = None
        else:
            raise HTTPException(status_code=401, detail="malformed bearer token")
        try:
            token = parse_bearer_authorization(header)
        except BearerAuthenticationError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from None
        try:
            principal = authenticator.authenticate_bearer_token(token)
        except Exception:
            raise HTTPException(
                status_code=503, detail="authentication unavailable"
            ) from None
        if principal is None or not principal.tenant_id:
            raise HTTPException(status_code=401, detail="invalid bearer token")
        return principal

    def _require_tenant(tenant_id: str) -> TenantConfig:
        try:
            return store.get(tenant_id)
        except KeyError:
            raise HTTPException(
                status_code=403, detail=f"unknown tenant: {tenant_id}"
            ) from None

    def _authorize_tenant(
        principal: ControlPlanePrincipal, tenant_id: str
    ) -> TenantConfig:
        if principal.tenant_id != tenant_id:
            raise HTTPException(status_code=403, detail="tenant not authorized")
        return _require_tenant(tenant_id)

    _Principal = Annotated[ControlPlanePrincipal, Depends(_authenticate)]

    @app.post("/v1/decide")
    def decide(body: _DecideBody, principal: _Principal) -> DecisionResponse:
        """Evaluate a DecisionRequest against the tenant's own policy."""
        config = _authorize_tenant(principal, body.tenant_id)
        if body.request.tenant_id != body.tenant_id:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"tenant mismatch: path/body tenant '{body.tenant_id}' != "
                    f"request tenant '{body.request.tenant_id}'"
                ),
            )
        engine = PolicyEngine(config.policy, config.cost_profile)
        return engine.decide(body.request)

    @app.get("/v1/tenants/{tenant_id}/config")
    def get_config(tenant_id: str, principal: _Principal) -> dict[str, object]:
        """Return the tenant's active policy surface."""
        config = _authorize_tenant(principal, tenant_id)
        return {
            "policy_id": config.policy.id,
            "cost_model_id": config.policy.cost_model_id,
            "escalation_threshold": config.policy.escalation_threshold,
            "allowlist": config.policy.allowlist,
        }

    @app.post("/v1/tenants/{tenant_id}/events", status_code=201)
    def post_event(
        tenant_id: str, event: DecisionEvent, principal: _Principal
    ) -> dict[str, str]:
        """Append a DecisionEvent to the audit ledger; 501 when no ledger.

        A duplicate event_id returns 409 (idempotent retry semantics on an
        append-only endpoint), not a 500.
        """
        _authorize_tenant(principal, tenant_id)
        if ledger is None:
            raise HTTPException(status_code=501, detail="no ledger configured")
        stored = event.model_copy(update={"tenant_id": tenant_id})
        try:
            chain_hash = ledger.append(stored)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        return {"event_id": stored.event_id, "chain_hash": chain_hash}

    @app.get("/v1/health")
    def health(request: Request) -> dict[str, object]:
        """Return liveness; tenant count visibility is controlled by health_public."""
        if not health_public or request.headers.get("authorization") is not None:
            _authenticate(request)
        return {"status": "ok", "tenants": len(store)}

    return app
