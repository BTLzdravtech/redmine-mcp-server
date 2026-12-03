"""FastMCP OAuthProxy factory for Redmine OAuth."""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path

from fastmcp import settings
from fastmcp.server.auth import AccessToken, MultiAuth, TokenVerifier
from fastmcp.server.auth.oauth_proxy import OAuthProxy
from fastmcp.server.auth.providers.introspection import IntrospectionTokenVerifier
from pydantic import AnyHttpUrl

from ._env import (
    DIRECT_TOKEN_CLIENT_IDS_VAR,
    get_allowed_client_redirect_uris,
    get_direct_token_client_ids,
    get_oauth_proxy_access_token_expiry_seconds,
    get_required,
    get_required_secret,
    get_secret,
)
from .oauth_scopes import advertised_scopes

logger = logging.getLogger(__name__)

INTROSPECTION_GUIDANCE = (
    "Register a confidential OAuth client in Redmine and configure "
    "Doorkeeper's allow_token_introspection block to accept it "
    "(see docs/oauth-setup.md Step 2 for the walkthrough)."
)


def oauth_proxy_store_path() -> Path:
    """Return the directory holding OAuthProxy's encrypted state.

    FastMCP writes client registrations, in-flight authorization
    transactions, and upstream-token mappings below
    ``settings.home / "oauth-proxy" / <signing-key fingerprint>``. This
    returns the stable parent, which is the directory an operator has to
    keep on a persistent volume.

    Resolved on each call rather than at import so that a test (or a late
    ``FASTMCP_HOME``) is reflected instead of frozen.
    """
    return settings.home / "oauth-proxy"


def log_oauth_proxy_store_path(auth_mode: str) -> None:
    """Log where OAuthProxy state lives, and warn if it is not durable.

    With ``FASTMCP_HOME`` unset, the store resolves into the running
    user's data directory, which in a container is thrown away on every
    rebuild. Nothing errors; every client simply has to reauthorize. That
    is hard to trace back to a deploy, so the path is stated up front.
    """
    if auth_mode != "oauth-proxy":
        return

    logger.info("OAuthProxy state directory: %s", oauth_proxy_store_path())
    if not os.environ.get("FASTMCP_HOME"):
        logger.warning(
            "FASTMCP_HOME is not set, so the directory above is whatever "
            "FastMCP resolved on its own. In a container that is discarded "
            "on rebuild and every client must reauthorize. Set FASTMCP_HOME "
            "to a persistent volume (see docs/oauth-setup.md)."
        )


def _redmine_endpoint(redmine_url: str, path: str) -> AnyHttpUrl:
    """Build a Redmine OAuth endpoint URL from a Redmine issuer URL."""
    return AnyHttpUrl(f"{str(AnyHttpUrl(redmine_url)).rstrip('/')}/{path.lstrip('/')}")


def _build_introspection_verifier(redmine_url: str) -> IntrospectionTokenVerifier:
    """Doorkeeper introspection verifier for ``{REDMINE_URL}/oauth/introspect``.

    ``required_scopes`` stays unset, as in ``oauth`` mode: per-tool scopes
    are enforced by ``ScopeEnforcementMiddleware``. Results are not cached
    (FastMCP's default), so a token revoked in Redmine is refused on its
    next request.
    """
    return IntrospectionTokenVerifier(
        introspection_url=str(_redmine_endpoint(redmine_url, "/oauth/introspect")),
        client_id=get_required(
            "REDMINE_INTROSPECT_CLIENT_ID",
            error_text=INTROSPECTION_GUIDANCE,
        ),
        client_secret=get_required_secret(
            "REDMINE_INTROSPECT_CLIENT_SECRET",
            error_text=INTROSPECTION_GUIDANCE,
        ),
    )


def build_oauth_proxy() -> OAuthProxy:
    """Construct FastMCP OAuthProxy for Redmine-backed OAuth."""
    redmine_url = get_required(
        "REDMINE_URL",
        error_text="OAuth proxy mode requires this value. See docs/oauth-setup.md.",
    )
    base_url = get_required(
        "REDMINE_MCP_BASE_URL",
        error_text=(
            "OAuth proxy mode requires this value. "
            "Set it to the public MCP base URL."
        ),
    )
    upstream_client_id = os.getenv("REDMINE_OAUTH_CLIENT_ID") or get_required(
        "REDMINE_INTROSPECT_CLIENT_ID",
        error_text=INTROSPECTION_GUIDANCE,
    )
    upstream_client_secret = get_secret("REDMINE_OAUTH_CLIENT_SECRET") or (
        get_required_secret(
            "REDMINE_INTROSPECT_CLIENT_SECRET",
            error_text=INTROSPECTION_GUIDANCE,
        )
    )
    jwt_signing_key = get_required_secret(
        "REDMINE_MCP_JWT_SIGNING_KEY",
        error_text=(
            "OAuth proxy mode requires this value. FastMCP uses it to sign "
            "proxy tokens and derive encrypted storage."
        ),
    )
    verifier = _build_introspection_verifier(redmine_url)

    return OAuthProxy(
        upstream_authorization_endpoint=str(
            _redmine_endpoint(redmine_url, "/oauth/authorize")
        ),
        upstream_token_endpoint=str(_redmine_endpoint(redmine_url, "/oauth/token")),
        upstream_client_id=upstream_client_id,
        upstream_client_secret=upstream_client_secret,
        upstream_revocation_endpoint=str(
            _redmine_endpoint(redmine_url, "/oauth/revoke")
        ),
        token_verifier=verifier,
        base_url=base_url,
        jwt_signing_key=jwt_signing_key,
        valid_scopes=advertised_scopes(),
        require_authorization_consent="external",
        allowed_client_redirect_uris=get_allowed_client_redirect_uris(),
        fastmcp_access_token_expiry_seconds=(
            get_oauth_proxy_access_token_expiry_seconds()
        ),
    )


# Source names MultiAuth records for each path; they appear in the
# AccessToken's qualified ``client_id``.
PROXY_SOURCE_ID = "oauth-proxy"
DIRECT_SOURCE_ID = "redmine-direct"


def _unverified_jwt_issuer(token: str) -> str | None:
    """The ``iss`` claim of a JWT-shaped token, without checking anything.

    Only used to route a token, never to trust it: see
    :meth:`DirectRedmineTokenVerifier._is_proxy_token`.
    """
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload))
    except (ValueError, TypeError):
        return None
    issuer = claims.get("iss") if isinstance(claims, dict) else None
    return issuer if isinstance(issuer, str) else None


class DirectRedmineTokenVerifier(TokenVerifier):
    """Accept a plain Redmine access token issued to an allowed application.

    Used in ``oauth-proxy`` mode behind ``REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS``,
    after the proxy itself has declined the token. The token is checked by
    Doorkeeper introspection, exactly as ``oauth`` mode checks it, and is
    then accepted only if the introspection response names one of the
    allowed client IDs. The resulting ``AccessToken`` carries the Redmine
    token, scopes and ``sub`` the same way a proxy token's does, so scope
    enforcement, the Redmine call and caller identity treat both alike.

    Every refusal answers ``None`` (a 401) and logs why. The token itself is
    never logged.
    """

    def __init__(
        self,
        *,
        introspector: IntrospectionTokenVerifier,
        allowed_client_ids: frozenset[str],
        proxy_issuer: str,
    ):
        super().__init__(
            base_url=introspector.base_url,
            required_scopes=introspector.required_scopes,
        )
        if not allowed_client_ids:
            raise ValueError("allowed_client_ids must name at least one client")
        self.introspector = introspector
        self.allowed_client_ids = frozenset(allowed_client_ids)
        self.proxy_issuer = proxy_issuer

    def _is_proxy_token(self, token: str) -> bool:
        """Whether the token claims to come from this server's proxy.

        Such a token is for the proxy alone to judge, and MultiAuth only
        reaches this verifier once the proxy has refused it (expired, its
        upstream session gone, a bad signature). Sending it on to Redmine
        would hand this server's own token to another service, so it is
        stopped here. The claim is read unverified because it only decides
        where the token may go: forging it can only get a token refused.
        """
        return _unverified_jwt_issuer(token) == self.proxy_issuer

    async def verify_token(self, token: str) -> AccessToken | None:
        if self._is_proxy_token(token):
            logger.debug(
                "Direct Redmine token path skipped a token issued by this "
                "server's OAuth proxy; the proxy had already refused it."
            )
            return None

        result = await self.introspector.verify_token(token)
        if result is None:
            logger.info(
                "Refused a bearer token: neither the OAuth proxy nor Redmine "
                "introspection accepted it (unknown, inactive, revoked or "
                "expired token, or the introspection request failed; "
                "FASTMCP_LOG_LEVEL=DEBUG logs which)."
            )
            return None

        # Read the response's own client_id: AccessToken.client_id falls
        # back to ``sub`` (or "unknown") when the response has none, and a
        # user id must never satisfy the allow list.
        claims = result.claims if isinstance(result.claims, dict) else {}
        client_id = claims.get("client_id")
        if not isinstance(client_id, str) or not client_id:
            logger.warning(
                "Refused a direct Redmine token: the introspection response "
                "names no client_id, so the issuing application cannot be "
                "checked against %s.",
                DIRECT_TOKEN_CLIENT_IDS_VAR,
            )
            return None
        if client_id not in self.allowed_client_ids:
            logger.warning(
                "Refused a direct Redmine token issued to client_id %r, "
                "which is not listed in %s.",
                client_id,
                DIRECT_TOKEN_CLIENT_IDS_VAR,
            )
            return None

        logger.debug("Accepted a direct Redmine token from client_id %r.", client_id)
        return result


def build_oauth_proxy_auth() -> OAuthProxy | MultiAuth:
    """The auth provider for ``oauth-proxy`` mode.

    Without ``REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS`` this is the plain
    OAuthProxy, unchanged. With it, the proxy is wrapped in FastMCP's
    MultiAuth together with a :class:`DirectRedmineTokenVerifier`: the proxy
    is tried first, and owns every route and discovery document, so the
    server still advertises itself as the authorization server.
    """
    proxy = build_oauth_proxy()
    allowed = get_direct_token_client_ids()
    if not allowed:
        return proxy

    redmine_url = get_required("REDMINE_URL")
    direct = DirectRedmineTokenVerifier(
        introspector=_build_introspection_verifier(redmine_url),
        allowed_client_ids=allowed,
        proxy_issuer=str(proxy.issuer_url),
    )
    logger.info(
        "oauth-proxy also accepts plain Redmine access tokens issued to: %s",
        ", ".join(sorted(allowed)),
    )
    return MultiAuth(
        server=proxy,
        verifiers={DIRECT_SOURCE_ID: direct},
        server_source_id=PROXY_SOURCE_ID,
    )
