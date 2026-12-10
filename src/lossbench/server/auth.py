"""Bearer-token authentication primitives for the control-plane service.

These classes establish a code boundary only: caller identity is injected by the
application constructor and compared with the requested tenant before any tenant
surface runs. They are not evidence of production security, external identity
integration, secret management, or safe deployment.
"""

import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

# RFC 6750 b64token. Whitespace is deliberately excluded so a malformed or
# ambiguous Authorization header cannot be interpreted as a valid bearer token.
_BEARER_HEADER = re.compile(r"^Bearer ([A-Za-z0-9\-._~+/]+=*)$", re.IGNORECASE)


@dataclass(frozen=True)
class ControlPlanePrincipal:
    """Authenticated caller identity exposed to tenant authorization."""

    tenant_id: str


class TenantAuthenticator(Protocol):
    """Constructor-injected authentication boundary used by the service.

    Implementations must return ``None`` for an unknown or invalid token and
    must not persist the token. Returning a principal is authentication only;
    the application still compares ``principal.tenant_id`` with the tenant in
    the request before authorizing a tenant surface.
    """

    def authenticate_bearer_token(self, token: str) -> ControlPlanePrincipal | None:
        """Return the principal for a syntactically valid bearer token."""
        ...


class StaticBearerAuthenticator:
    """In-memory token-to-tenant authenticator for tests and local harnesses.

    The mapping is token -> tenant_id. Tokens are compared with
    ``secrets.compare_digest`` and are never returned, logged, or included in
    tenant authorization decisions.
    This is a test/local-control-plane boundary, not secret-management evidence.
    """

    def __init__(self, tokens: Mapping[str, str]) -> None:
        entries: list[tuple[str, str]] = []
        for token, tenant_id in tokens.items():
            if not _BEARER_HEADER.fullmatch(f"Bearer {token}"):
                raise ValueError("invalid bearer token in authenticator configuration")
            if not tenant_id or tenant_id.strip() != tenant_id:
                raise ValueError("invalid tenant id in authenticator configuration")
            entries.append((token, tenant_id))
        self._entries = tuple(entries)

    def authenticate_bearer_token(self, token: str) -> ControlPlanePrincipal | None:
        """Return the mapped tenant principal, or ``None`` for an unknown token."""
        for expected, tenant_id in self._entries:
            if secrets.compare_digest(expected, token):
                return ControlPlanePrincipal(tenant_id=tenant_id)
        return None


class BearerAuthenticationError(ValueError):
    """The Authorization header is absent or not exactly one bearer token."""


def parse_bearer_authorization(header: str | None) -> str:
    """Parse one RFC 6750 bearer Authorization header or fail closed.

    The returned token is authentication input only. Callers must not log it,
    place it in response details, or write it to a ledger.
    """
    if header is None:
        raise BearerAuthenticationError("missing bearer token")
    match = _BEARER_HEADER.fullmatch(header)
    if match is None:
        raise BearerAuthenticationError("malformed bearer token")
    return match.group(1)
