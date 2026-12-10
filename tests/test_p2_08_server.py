import json
import logging
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from lossbench.ledger.store import AuditLedger
from lossbench.schema import CostProfile, DecisionEvent, DecisionKind, PolicyBundle
from lossbench.server import TenantConfig, TenantStore, create_app
from lossbench.server.auth import (
    ControlPlanePrincipal,
    StaticBearerAuthenticator,
    parse_bearer_authorization,
)

FLAT = CostProfile(
    id="test-flat",
    description="test profile",
    severity_costs={"LOW": 1.0, "MEDIUM": 1.0, "HIGH": 1.0, "CRITICAL": 1.0},
    escalate_cost=1.0,
)

TEST_TOKENS = {
    "test-token-a": "tenant-a",
    "test-token-b": "tenant-b",
    "test-token-ghost": "ghost",
}
TENANT_TOKENS = {tenant: token for token, tenant in TEST_TOKENS.items()}


def permissive_bundle(policy_id, allowlist=None):
    return PolicyBundle(
        id=policy_id,
        cost_model_id="flat",
        escalation_threshold=1.0,
        allowlist=allowlist or [],
    )


def decide_body(tenant_id, tool, p=0.1):
    return {
        "tenant_id": tenant_id,
        "request": {
            "tenant_id": tenant_id,
            "task_type": "reconciliation",
            "trajectory_state": {"severity": "LOW"},
            "proposed_action": {"tool": tool},
            "risk_features": {"calibrated_p": p},
            "available_models": [],
            "policy_ref": "pol-1",
        },
    }


def make_event(event_id="ev-1", tenant_id="tenant-a"):
    return DecisionEvent(
        event_id=event_id,
        tenant_id=tenant_id,
        trace_id="tr-1",
        trajectory_id="traj-1",
        task_id="task-1",
        timestamp=datetime.now(UTC),
        input_snapshot_hash="abc",
        prompt_hash="abc",
        model_id="m1",
        decision=DecisionKind.ALLOW,
        policy_id="pol-a",
        cost_model_id="flat",
    )


def authenticator():
    return StaticBearerAuthenticator(TEST_TOKENS)


def bearer(tenant_id):
    return {"Authorization": f"Bearer {TENANT_TOKENS[tenant_id]}"}


def app_with_auth(store, ledger=None, *, health_public=True):
    return create_app(
        store,
        ledger,
        authenticator=authenticator(),
        health_public=health_public,
    )


def registered_store():
    store = TenantStore()
    store.register(TenantConfig("tenant-a", permissive_bundle("pol-a"), FLAT))
    return store


def test_health_public_by_explicit_default():
    store = TenantStore()
    with TestClient(create_app(store)) as client:
        resp = client.get("/v1/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "tenants": 0}


def test_public_health_still_rejects_malformed_bearer_when_supplied():
    store = registered_store()
    with TestClient(app_with_auth(store)) as client:
        malformed = client.get("/v1/health", headers={"Authorization": "Bearer"})
        valid = client.get("/v1/health", headers=bearer("tenant-a"))
    assert malformed.status_code == 401
    assert malformed.json()["detail"] == "malformed bearer token"
    assert valid.status_code == 200


def test_health_private_when_explicitly_configured():
    store = registered_store()
    with TestClient(app_with_auth(store, health_public=False)) as client:
        missing = client.get("/v1/health")
        authenticated = client.get("/v1/health", headers=bearer("tenant-a"))
    assert missing.status_code == 401
    assert authenticated.status_code == 200
    assert authenticated.json() == {"status": "ok", "tenants": 1}


def test_decide_allowed_for_correct_tenant_credential():
    store = registered_store()
    with TestClient(app_with_auth(store)) as client:
        resp = client.post(
            "/v1/decide", json=decide_body("tenant-a", "read"), headers=bearer("tenant-a")
        )
    assert resp.status_code == 200
    assert resp.json()["decision"] == DecisionKind.ALLOW.value


def test_decide_tenant_isolation():
    store = TenantStore()
    store.register(
        TenantConfig("tenant-a", permissive_bundle("pol-a", allowlist=["tool_x"]), FLAT)
    )
    deny_b = PolicyBundle(
        id="pol-b",
        cost_model_id="flat",
        escalation_threshold=1.0,
        deny=["tool_x"],
    )
    store.register(TenantConfig("tenant-b", deny_b, FLAT))
    with TestClient(app_with_auth(store)) as client:
        allowed = client.post(
            "/v1/decide", json=decide_body("tenant-a", "tool_x"), headers=bearer("tenant-a")
        )
        denied = client.post(
            "/v1/decide", json=decide_body("tenant-b", "tool_x"), headers=bearer("tenant-b")
        )
    assert allowed.status_code == 200
    assert denied.status_code == 200
    assert allowed.json()["decision"] == DecisionKind.ALLOW.value
    assert denied.json()["decision"] == DecisionKind.DENY.value


def test_decide_unknown_tenant_403_with_authenticated_unknown_principal():
    store = TenantStore()
    with TestClient(app_with_auth(store)) as client:
        resp = client.post(
            "/v1/decide", json=decide_body("ghost", "read"), headers=bearer("ghost")
        )
    assert resp.status_code == 403


def test_decide_invalid_request_400_with_valid_credential():
    store = registered_store()
    body = decide_body("tenant-a", "read")
    del body["request"]["policy_ref"]
    with TestClient(app_with_auth(store)) as client:
        resp = client.post("/v1/decide", json=body, headers=bearer("tenant-a"))
    assert resp.status_code == 400


def test_config_endpoint_correct_tenant_allowed():
    store = TenantStore()
    bundle = permissive_bundle("pol-a", allowlist=["read", "post"])
    store.register(TenantConfig("tenant-a", bundle, FLAT))
    with TestClient(app_with_auth(store)) as client:
        resp = client.get("/v1/tenants/tenant-a/config", headers=bearer("tenant-a"))
    assert resp.status_code == 200
    assert resp.json() == {
        "policy_id": "pol-a",
        "cost_model_id": "flat",
        "escalation_threshold": 1.0,
        "allowlist": ["read", "post"],
    }


def test_events_endpoint_501_without_ledger_after_authorization():
    store = registered_store()
    event = make_event()
    with TestClient(app_with_auth(store)) as client:
        resp = client.post(
            "/v1/tenants/tenant-a/events",
            json=event.model_dump(mode="json"),
            headers=bearer("tenant-a"),
        )
    assert resp.status_code == 501


def test_events_endpoint_201_with_correct_tenant_credential_and_ledger():
    store = registered_store()
    ledger = AuditLedger()
    event = make_event(event_id="ev-1")
    with TestClient(app_with_auth(store, ledger)) as client:
        resp = client.post(
            "/v1/tenants/tenant-a/events",
            json=event.model_dump(mode="json"),
            headers=bearer("tenant-a"),
        )
    assert resp.status_code == 201
    stored = ledger.get("ev-1")
    assert stored is not None
    assert stored.event_id == "ev-1"
    assert stored.tenant_id == "tenant-a"


@pytest.mark.parametrize(
    "method,url,kwargs",
    [
        ("post", "/v1/decide", {"json": decide_body("tenant-a", "read")}),
        ("get", "/v1/tenants/tenant-a/config", {}),
        (
            "post",
            "/v1/tenants/tenant-a/events",
            {"json": make_event().model_dump(mode="json")},
        ),
    ],
)
def test_tenant_surfaces_fail_closed_without_authenticator(method, url, kwargs):
    store = registered_store()
    with TestClient(create_app(store, AuditLedger())) as client:
        resp = getattr(client, method)(url, **kwargs)
    assert resp.status_code == 401
    assert resp.json()["detail"] == "authentication required"


@pytest.mark.parametrize(
    "method,url,kwargs",
    [
        ("post", "/v1/decide", {"json": decide_body("tenant-a", "read")}),
        ("get", "/v1/tenants/tenant-a/config", {}),
        (
            "post",
            "/v1/tenants/tenant-a/events",
            {"json": make_event().model_dump(mode="json")},
        ),
    ],
)
def test_missing_or_unknown_bearer_rejected_on_tenant_surfaces(method, url, kwargs):
    store = registered_store()
    with TestClient(app_with_auth(store, AuditLedger())) as client:
        missing = getattr(client, method)(url, **kwargs)
        unknown = getattr(client, method)(
            url, headers={"Authorization": "Bearer not-configured"}, **kwargs
        )
    assert missing.status_code == 401
    assert unknown.status_code == 401
    assert missing.json()["detail"] == "missing bearer token"
    assert unknown.json()["detail"] == "invalid bearer token"


@pytest.mark.parametrize(
    "header",
    [
        "Bearer",
        "Bearer ",
        "Token test-token-a",
        "Bearer test-token-a extra",
        "Bearer  test-token-a",
        "Bearer test token",
        "Bearer\ttest-token-a",
    ],
)
def test_malformed_bearer_rejected(header):
    store = registered_store()
    with TestClient(app_with_auth(store)) as client:
        resp = client.get(
            "/v1/tenants/tenant-a/config", headers={"Authorization": header}
        )
    assert resp.status_code == 401
    assert resp.json()["detail"] in {"missing bearer token", "malformed bearer token"}
    assert TENANT_TOKENS["tenant-a"] not in resp.text


@pytest.mark.parametrize(
    "method,url,kwargs",
    [
        ("post", "/v1/decide", {"json": decide_body("tenant-a", "read")}),
        ("get", "/v1/tenants/tenant-a/config", {}),
        (
            "post",
            "/v1/tenants/tenant-a/events",
            {"json": make_event().model_dump(mode="json")},
        ),
    ],
)
def test_wrong_tenant_credential_denied_and_not_ledgered(method, url, kwargs):
    store = registered_store()
    store.register(TenantConfig("tenant-b", permissive_bundle("pol-b"), FLAT))
    ledger = AuditLedger()
    with TestClient(app_with_auth(store, ledger)) as client:
        resp = getattr(client, method)(url, headers=bearer("tenant-b"), **kwargs)
    assert resp.status_code == 403
    assert resp.json()["detail"] == "tenant not authorized"
    assert ledger.read_all() == []


def test_nested_tenant_mismatch_still_400_for_correct_tenant():
    store = registered_store()
    body = decide_body("tenant-a", "read")
    body["request"]["tenant_id"] = "tenant-b"
    with TestClient(app_with_auth(store)) as client:
        resp = client.post("/v1/decide", json=body, headers=bearer("tenant-a"))
    assert resp.status_code == 400
    assert "tenant mismatch" in resp.json()["detail"]


def test_malformed_bearer_is_rejected_before_body_validation():
    store = registered_store()
    with TestClient(app_with_auth(store)) as client:
        resp = client.post(
            "/v1/decide",
            json={},
            headers={"Authorization": "Token malformed-test-token"},
        )
    assert resp.status_code == 401
    assert resp.json()["detail"] == "malformed bearer token"


def test_authenticator_failure_fails_closed_without_token_disclosure():
    class FailingAuthenticator:
        def authenticate_bearer_token(self, token: str):
            raise RuntimeError(f"broken backend for {token}")

    store = registered_store()
    token = TENANT_TOKENS["tenant-a"]
    app = create_app(store, authenticator=FailingAuthenticator())
    with TestClient(app) as client:
        resp = client.get("/v1/tenants/tenant-a/config", headers=bearer("tenant-a"))
    assert resp.status_code == 503
    assert resp.json()["detail"] == "authentication unavailable"
    assert token not in resp.text


def test_constructor_injected_authenticator_is_used():
    class OneShotAuthenticator:
        def authenticate_bearer_token(self, token: str):
            if token == "injected-test-token":
                return ControlPlanePrincipal("tenant-a")
            return None

    store = registered_store()
    app = create_app(store, authenticator=OneShotAuthenticator())
    with TestClient(app) as client:
        unauthorized = client.get(
            "/v1/tenants/tenant-a/config",
            headers=bearer("tenant-a"),
        )
        authorized = client.get(
            "/v1/tenants/tenant-a/config",
            headers={"Authorization": "Bearer injected-test-token"},
        )
    assert unauthorized.status_code == 401
    assert authorized.status_code == 200


def test_token_not_in_response_logs_or_ledger(caplog):
    store = registered_store()
    ledger = AuditLedger()
    token = TENANT_TOKENS["tenant-a"]
    event = make_event(event_id="ev-no-token")
    with caplog.at_level(logging.DEBUG):
        with TestClient(app_with_auth(store, ledger)) as client:
            denied = client.get(
                "/v1/tenants/tenant-a/config", headers=bearer("tenant-b")
            )
            accepted = client.post(
                "/v1/tenants/tenant-a/events",
                json=event.model_dump(mode="json"),
                headers=bearer("tenant-a"),
            )
    assert denied.status_code == 403
    assert accepted.status_code == 201
    assert token not in denied.text
    assert token not in accepted.text
    assert token not in caplog.text
    assert token not in json.dumps([item.model_dump(mode="json") for item in ledger.read_all()])


def test_authenticator_configuration_rejects_malformed_test_tokens():
    with pytest.raises(ValueError):
        StaticBearerAuthenticator({"bad token": "tenant-a"})
    with pytest.raises(ValueError):
        StaticBearerAuthenticator({"good-token": ""})


def test_parse_bearer_authorization_is_strict_and_does_not_echo_token():
    assert parse_bearer_authorization("Bearer abc-123") == "abc-123"
    with pytest.raises(ValueError) as excinfo:
        parse_bearer_authorization("Bearer abc-123 extra")
    assert "abc-123" not in str(excinfo.value)


def test_duplicate_tenant_raises():
    store = TenantStore()
    store.register(TenantConfig("tenant-a", permissive_bundle("pol-a"), FLAT))
    with pytest.raises(ValueError):
        store.register(TenantConfig("tenant-a", permissive_bundle("pol-b"), FLAT))


def test_health_counts_tenants_when_public():
    store = TenantStore()
    store.register(TenantConfig("tenant-a", permissive_bundle("pol-a"), FLAT))
    store.register(TenantConfig("tenant-b", permissive_bundle("pol-b"), FLAT))
    with TestClient(app_with_auth(store)) as client:
        resp = client.get("/v1/health")
    assert resp.status_code == 200
    assert resp.json()["tenants"] == 2
