"""oauth-proxy mode accepting plain Redmine tokens (direct-token allow list).

Doorkeeper is faked at the httpx transport boundary, as in
``test_oauth_auth.py``: both introspection verifiers (the proxy's own and the
direct path's) get an ``httpx.MockTransport`` client. Proxy tokens are minted
the way ``OAuthProxy`` mints them after a code exchange: an upstream token
set and a JTI mapping in its stores, plus a JWT from its issuer.
"""

import json
import logging
import secrets
import time
from urllib.parse import parse_qs

import httpx
import httpx2
import pytest
from fastmcp import Client, FastMCP, settings
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.server.auth import MultiAuth
from fastmcp.server.auth.oauth_proxy import OAuthProxy
from fastmcp.server.auth.oauth_proxy.models import JTIMapping, UpstreamTokenSet

from redmine_mcp_server import _caller, _client
from redmine_mcp_server._env import get_direct_token_client_ids
from redmine_mcp_server._oauth_proxy import (
    DIRECT_SOURCE_ID,
    DirectRedmineTokenVerifier,
    build_oauth_proxy_auth,
)
from redmine_mcp_server._scope_middleware import ScopeEnforcementMiddleware

BASE_URL = "https://mcp.example"
AGENT_APP = "agent-app-uid"
OTHER_APP = "some-other-app-uid"
PROXY_UPSTREAM_APP = "introspect-client"

# Tokens are distinctive so a leak into the log is unambiguous.
DIRECT_TOKEN = "direct-redmine-token-" + "d" * 24
PROXY_UPSTREAM_TOKEN = "proxy-upstream-redmine-token-" + "u" * 24


class FakeDoorkeeper:
    """``POST /oauth/introspect`` with a table of known tokens."""

    def __init__(self):
        self.responses = {}
        self.seen = []
        self.unreachable = False
        self.status = 200

    def active(self, token, *, client_id, scope="view_issues", sub="42"):
        body = {"active": True, "scope": scope, "exp": int(time.time()) + 3600}
        if client_id is not None:
            body["client_id"] = client_id
        if sub is not None:
            body["sub"] = sub
        self.responses[token] = body

    def handler(self, request: httpx.Request) -> httpx.Response:
        token = parse_qs(request.content.decode())["token"][0]
        self.seen.append(token)
        if self.unreachable:
            raise httpx.ConnectError("connection refused", request=request)
        if self.status != 200:
            return httpx.Response(self.status, text="upstream error")
        return httpx.Response(200, json=self.responses.get(token, {"active": False}))

    def client(self):
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


@pytest.fixture
def proxy_env(monkeypatch, tmp_path):
    monkeypatch.setenv("REDMINE_URL", "https://redmine.example")
    monkeypatch.setenv("REDMINE_MCP_BASE_URL", BASE_URL)
    monkeypatch.setenv("FASTMCP_STREAMABLE_HTTP_PATH", "/mcp")
    monkeypatch.setenv("REDMINE_INTROSPECT_CLIENT_ID", PROXY_UPSTREAM_APP)
    monkeypatch.setenv("REDMINE_INTROSPECT_CLIENT_SECRET", "introspect-secret")
    monkeypatch.setenv("REDMINE_MCP_JWT_SIGNING_KEY", "stable-test-signing-key")
    monkeypatch.delenv("REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS", raising=False)
    monkeypatch.delenv("REDMINE_MCP_READ_ONLY", raising=False)
    monkeypatch.setattr(settings, "home", tmp_path)
    # _client and _caller decide by the configured mode.
    monkeypatch.setattr(_client, "REDMINE_AUTH_MODE", "oauth-proxy")


@pytest.fixture
def doorkeeper():
    return FakeDoorkeeper()


def _proxy(auth):
    return auth.server if isinstance(auth, MultiAuth) else auth


def _build(monkeypatch, doorkeeper, client_ids=None):
    """Build the oauth-proxy provider with every introspection call faked."""
    if client_ids is None:
        monkeypatch.delenv("REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS", raising=False)
    else:
        monkeypatch.setenv("REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS", client_ids)
    auth = build_oauth_proxy_auth()
    # Creates the proxy's JWT issuer; building the HTTP app does it too.
    auth.set_mcp_path("/mcp")
    _proxy(auth)._token_validator._http_client = doorkeeper.client()
    if isinstance(auth, MultiAuth):
        for verifier in auth.verifiers:
            verifier.introspector._http_client = doorkeeper.client()
    return auth


async def _mint_proxy_token(
    auth, *, upstream_token=PROXY_UPSTREAM_TOKEN, expires_in=600
):
    """A token as OAuthProxy issues it after a completed authorization."""
    proxy = _proxy(auth)
    now = time.time()
    upstream_id = secrets.token_urlsafe(8)
    jti = secrets.token_urlsafe(16)
    await proxy._upstream_token_store.put(
        key=upstream_id,
        value=UpstreamTokenSet(
            upstream_token_id=upstream_id,
            access_token=upstream_token,
            refresh_token=None,
            refresh_token_expires_at=None,
            expires_at=now + 3600,
            token_type="Bearer",
            scope="view_issues",
            client_id="desktop-mcp-client",
            created_at=now,
        ),
        ttl=3600,
    )
    await proxy._jti_mapping_store.put(
        key=jti,
        value=JTIMapping(jti=jti, upstream_token_id=upstream_id, created_at=now),
        ttl=3600,
    )
    return proxy.jwt_issuer.issue_access_token(
        client_id="desktop-mcp-client",
        scopes=["view_issues"],
        jti=jti,
        expires_in=expires_in,
    )


def _http_app(auth):
    from redmine_mcp_server.main import build_authenticated_app

    return build_authenticated_app(FastMCP("direct_token_test", auth=auth), auth)


async def _post_mcp(auth, token):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_http_app(auth)), base_url=BASE_URL
    ) as client:
        return await client.post(
            "/mcp", json={}, headers={"Authorization": f"Bearer {token}"}
        )


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class TestSetting:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("", frozenset()),
            ("   ", frozenset()),
            ("a", frozenset({"a"})),
            ("a,b c ,, d", frozenset({"a", "b", "c", "d"})),
        ],
    )
    def test_parses_comma_or_space_separated(self, monkeypatch, raw, expected):
        monkeypatch.setenv("REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS", raw)
        assert get_direct_token_client_ids() == expected

    def test_unset_is_off(self, monkeypatch):
        monkeypatch.delenv("REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS", raising=False)
        assert get_direct_token_client_ids() == frozenset()

    @pytest.mark.parametrize("raw", ["*", "app-a, *"])
    def test_wildcard_is_refused(self, monkeypatch, raw):
        monkeypatch.setenv("REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS", raw)
        with pytest.raises(RuntimeError, match="does not accept"):
            get_direct_token_client_ids()

    def test_verifier_requires_a_client(self, proxy_env):
        from fastmcp.server.auth.providers.introspection import (
            IntrospectionTokenVerifier,
        )

        with pytest.raises(ValueError):
            DirectRedmineTokenVerifier(
                introspector=IntrospectionTokenVerifier(
                    introspection_url="https://redmine.example/oauth/introspect",
                    client_id="x",
                    client_secret="y",
                ),
                allowed_client_ids=frozenset(),
                proxy_issuer=BASE_URL + "/",
            )

    @pytest.mark.parametrize("mode", ["oauth", "legacy", "api-key-login"])
    def test_warns_outside_oauth_proxy(self, monkeypatch, caplog, mode):
        from redmine_mcp_server.main import warn_if_direct_tokens_ignored

        monkeypatch.setenv("REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS", AGENT_APP)
        with caplog.at_level(logging.WARNING):
            warn_if_direct_tokens_ignored(mode)
        assert "REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS" in caplog.text
        assert "no effect" in caplog.text
        if mode == "oauth":
            assert "does not restrict tokens by application" in caplog.text

    @pytest.mark.parametrize("value", [None, AGENT_APP])
    def test_no_warning_when_unset_or_in_oauth_proxy(self, monkeypatch, caplog, value):
        from redmine_mcp_server.main import warn_if_direct_tokens_ignored

        if value is None:
            monkeypatch.delenv("REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS", raising=False)
            mode = "oauth"
        else:
            monkeypatch.setenv("REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS", value)
            mode = "oauth-proxy"
        with caplog.at_level(logging.WARNING):
            warn_if_direct_tokens_ignored(mode)
        assert "REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS" not in caplog.text

    def test_server_selects_the_wrapped_provider(self, proxy_env, monkeypatch):
        from redmine_mcp_server.server import _select_auth_provider

        monkeypatch.setenv("REDMINE_MCP_DIRECT_TOKEN_CLIENT_IDS", AGENT_APP)
        auth = _select_auth_provider("oauth-proxy")
        assert isinstance(auth, MultiAuth)
        assert isinstance(auth.server, OAuthProxy)


# ---------------------------------------------------------------------------
# Feature off
# ---------------------------------------------------------------------------


class TestFeatureOff:
    def test_provider_is_the_plain_proxy(self, proxy_env, monkeypatch, doorkeeper):
        auth = _build(monkeypatch, doorkeeper)
        assert type(auth) is OAuthProxy

    async def test_plain_redmine_token_refused(
        self, proxy_env, monkeypatch, doorkeeper
    ):
        doorkeeper.active(DIRECT_TOKEN, client_id=AGENT_APP)
        auth = _build(monkeypatch, doorkeeper)

        assert await auth.verify_token(DIRECT_TOKEN) is None
        response = await _post_mcp(auth, DIRECT_TOKEN)

        assert response.status_code == 401
        # The proxy never asks Redmine about a token it did not issue.
        assert doorkeeper.seen == []


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


async def _discovery(auth):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_http_app(auth)), base_url=BASE_URL
    ) as client:
        as_doc = await client.get("/.well-known/oauth-authorization-server")
        oidc = await client.get("/.well-known/openid-configuration")
        prm = await client.get("/.well-known/oauth-protected-resource/mcp")
        challenge = await client.post("/mcp", json={})
    assert as_doc.status_code == prm.status_code == 200
    assert challenge.status_code == 401
    return {
        "as": as_doc.content,
        "oidc": (oidc.status_code, oidc.content),
        "prm": prm.content,
        "www-authenticate": challenge.headers["www-authenticate"],
    }


class TestDiscovery:
    async def test_documents_identical_with_feature_on(
        self, proxy_env, monkeypatch, doorkeeper
    ):
        off = await _discovery(_build(monkeypatch, doorkeeper))
        on = await _discovery(_build(monkeypatch, doorkeeper, AGENT_APP))

        assert on == off
        as_doc = json.loads(on["as"])
        assert as_doc["issuer"] == BASE_URL + "/"
        assert as_doc["authorization_endpoint"] == BASE_URL + "/authorize"
        assert as_doc["token_endpoint"] == BASE_URL + "/token"
        assert "redmine.example" not in on["as"].decode()
        assert json.loads(on["prm"])["authorization_servers"] == [BASE_URL + "/"]

    async def test_scope_refresh_reaches_discovery(
        self, proxy_env, monkeypatch, doorkeeper
    ):
        from redmine_mcp_server import oauth_scopes
        from redmine_mcp_server.server import refresh_advertised_scopes

        auth = _build(monkeypatch, doorkeeper, AGENT_APP)
        widened = [*oauth_scopes.advertised_scopes(), "view_acme_widgets"]
        monkeypatch.setattr(oauth_scopes, "advertised_scopes", lambda: widened)

        refresh_advertised_scopes(auth)
        docs = await _discovery(auth)

        assert "view_acme_widgets" in json.loads(docs["as"])["scopes_supported"]
        assert "view_acme_widgets" in json.loads(docs["prm"])["scopes_supported"]
        assert "view_acme_widgets" in auth.scopes_supported


# ---------------------------------------------------------------------------
# Token verification with the feature on
# ---------------------------------------------------------------------------


class TestProxyTokensFirst:
    async def test_proxy_token_still_works(self, proxy_env, monkeypatch, doorkeeper):
        doorkeeper.active(PROXY_UPSTREAM_TOKEN, client_id=PROXY_UPSTREAM_APP)
        auth = _build(monkeypatch, doorkeeper, AGENT_APP)
        token = await _mint_proxy_token(auth)

        result = await auth.verify_token(token)

        assert result is not None
        # The Redmine call uses the upstream token, never the proxy's JWT.
        assert result.token == PROXY_UPSTREAM_TOKEN
        assert json.loads(result.client_id)[0] == "oauth-proxy"
        # Only the upstream token was introspected, by the proxy itself.
        assert doorkeeper.seen == [PROXY_UPSTREAM_TOKEN]

    async def test_proxy_token_from_unlisted_upstream_app_is_unaffected(
        self, proxy_env, monkeypatch, doorkeeper
    ):
        """The allow list governs direct tokens only; the proxy's own
        upstream application need not be on it."""
        doorkeeper.active(PROXY_UPSTREAM_TOKEN, client_id=PROXY_UPSTREAM_APP)
        auth = _build(monkeypatch, doorkeeper, AGENT_APP)
        assert await auth.verify_token(await _mint_proxy_token(auth)) is not None

    @pytest.mark.parametrize("case", ["upstream-revoked", "no-mapping", "expired"])
    async def test_refused_proxy_token_never_reaches_introspection(
        self, proxy_env, monkeypatch, doorkeeper, case
    ):
        auth = _build(monkeypatch, doorkeeper, AGENT_APP)
        proxy = _proxy(auth)
        if case == "upstream-revoked":
            # The upstream token is unknown to Doorkeeper: inactive.
            token = await _mint_proxy_token(auth)
        elif case == "no-mapping":
            token = proxy.jwt_issuer.issue_access_token(
                client_id="c", scopes=["view_issues"], jti="unknown-jti"
            )
        else:
            token = await _mint_proxy_token(auth, expires_in=-60)

        assert await auth.verify_token(token) is None
        assert token not in doorkeeper.seen
        assert (await _post_mcp(auth, token)).status_code == 401
        assert token not in doorkeeper.seen


class TestDirectTokens:
    async def test_listed_active_token_accepted(
        self, proxy_env, monkeypatch, doorkeeper
    ):
        doorkeeper.active(DIRECT_TOKEN, client_id=AGENT_APP, scope="view_issues")
        auth = _build(monkeypatch, doorkeeper, f"{OTHER_APP}-x, {AGENT_APP}")

        result = await auth.verify_token(DIRECT_TOKEN)

        assert result is not None
        assert result.token == DIRECT_TOKEN
        assert result.scopes == ["view_issues"]
        assert result.subject == "42"
        assert result.original_client_id == AGENT_APP
        assert json.loads(result.client_id)[0] == DIRECT_SOURCE_ID
        assert doorkeeper.seen == [DIRECT_TOKEN]

    @pytest.mark.parametrize(
        "case",
        [
            "unlisted-app",
            "inactive",
            "introspection-unreachable",
            "introspection-http-error",
            "no-client-id",
            "unknown-token",
        ],
    )
    async def test_refusals_are_401(self, proxy_env, monkeypatch, doorkeeper, case):
        if case == "unlisted-app":
            doorkeeper.active(DIRECT_TOKEN, client_id=OTHER_APP)
        elif case == "inactive":
            doorkeeper.responses[DIRECT_TOKEN] = {
                "active": False,
                "client_id": AGENT_APP,
            }
        elif case == "introspection-unreachable":
            doorkeeper.active(DIRECT_TOKEN, client_id=AGENT_APP)
            doorkeeper.unreachable = True
        elif case == "introspection-http-error":
            doorkeeper.active(DIRECT_TOKEN, client_id=AGENT_APP)
            doorkeeper.status = 500
        elif case == "no-client-id":
            # A sub alone must not stand in for the client ID (FastMCP's
            # AccessToken.client_id falls back to it).
            doorkeeper.active(DIRECT_TOKEN, client_id=None, sub=AGENT_APP)
        auth = _build(monkeypatch, doorkeeper, AGENT_APP)

        assert await auth.verify_token(DIRECT_TOKEN) is None
        response = await _post_mcp(auth, DIRECT_TOKEN)

        assert response.status_code == 401
        assert DIRECT_TOKEN not in response.text
        assert doorkeeper.seen  # it was actually checked

    async def test_revocation_applies_on_next_request(
        self, proxy_env, monkeypatch, doorkeeper
    ):
        """No introspection cache: a revoked token stops working at once."""
        doorkeeper.active(DIRECT_TOKEN, client_id=AGENT_APP)
        auth = _build(monkeypatch, doorkeeper, AGENT_APP)
        assert await auth.verify_token(DIRECT_TOKEN) is not None

        doorkeeper.responses[DIRECT_TOKEN] = {"active": False}

        assert await auth.verify_token(DIRECT_TOKEN) is None
        assert doorkeeper.seen == [DIRECT_TOKEN, DIRECT_TOKEN]

    async def test_refusal_reasons_logged_without_token(
        self, proxy_env, monkeypatch, doorkeeper, caplog
    ):
        auth = _build(monkeypatch, doorkeeper, AGENT_APP)
        fastmcp_logger = logging.getLogger("fastmcp")
        fastmcp_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.DEBUG):
                doorkeeper.active(DIRECT_TOKEN, client_id=OTHER_APP)
                await auth.verify_token(DIRECT_TOKEN)
                unlisted = caplog.text

                doorkeeper.active(DIRECT_TOKEN, client_id=None)
                await auth.verify_token(DIRECT_TOKEN)

                doorkeeper.responses.clear()
                await auth.verify_token(DIRECT_TOKEN)

                doorkeeper.unreachable = True
                await auth.verify_token(DIRECT_TOKEN)
                doorkeeper.unreachable = False

                doorkeeper.status = 500
                await auth.verify_token(DIRECT_TOKEN)
                doorkeeper.status = 200

                doorkeeper.active(DIRECT_TOKEN, client_id=AGENT_APP)
                await auth.verify_token(DIRECT_TOKEN)

                doorkeeper.active(PROXY_UPSTREAM_TOKEN, client_id=PROXY_UPSTREAM_APP)
                proxy_token = await _mint_proxy_token(auth)
                await auth.verify_token(proxy_token)
                doorkeeper.responses.pop(PROXY_UPSTREAM_TOKEN)
                await auth.verify_token(proxy_token)
                doorkeeper.responses.clear()
                assert (await _post_mcp(auth, DIRECT_TOKEN)).status_code == 401
                assert (await _post_mcp(auth, proxy_token)).status_code == 401
        finally:
            fastmcp_logger.removeHandler(caplog.handler)

        assert OTHER_APP in unlisted and "not listed" in unlisted
        assert "names no client_id" in caplog.text
        assert "introspection request failed" in caplog.text
        for secret in (DIRECT_TOKEN, PROXY_UPSTREAM_TOKEN, proxy_token):
            assert secret not in caplog.text


# ---------------------------------------------------------------------------
# After the check: scopes, the Redmine call, caller identity
# ---------------------------------------------------------------------------


def _tool_server(auth):
    """A FastMCP server on the real auth provider with real tool names, so
    TOOL_SCOPES applies to them as it does in production."""
    mcp = FastMCP("direct_token_tools", auth=auth)
    mcp.add_middleware(ScopeEnforcementMiddleware())

    @mcp.tool()
    async def list_redmine_issues(project_id: str = "") -> dict:
        cred = _client.resolve_request_credential(strict=True)
        return {"bearer": cred.bearer, "kind": cred.kind}

    @mcp.tool()
    async def create_redmine_issue(project_id: str = "", subject: str = "") -> dict:
        return {"created": True}

    @mcp.tool()
    async def get_current_user() -> dict:
        return {"owner": await _caller.resolve_staged_upload_owner()}

    return mcp


class _Session:
    """An MCP client session over HTTP against the ASGI app, with a bearer."""

    def __init__(self, auth, token):
        self.app = _tool_server(auth).http_app(stateless_http=True)
        self.token = token

    async def __aenter__(self):
        app = self.app

        def factory(headers=None, timeout=None, auth=None, **_):
            return httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app),
                headers=headers,
                timeout=timeout,
                auth=auth,
            )

        self._lifespan = app.router.lifespan_context(app)
        await self._lifespan.__aenter__()
        transport = StreamableHttpTransport(
            f"{BASE_URL}/mcp", auth=self.token, httpx_client_factory=factory
        )
        self.client = Client(transport)
        await self.client.__aenter__()
        return self.client

    async def __aexit__(self, *exc):
        await self.client.__aexit__(*exc)
        await self._lifespan.__aexit__(*exc)


class TestAfterTheCheck:
    async def test_direct_token_reaches_redmine_as_itself(
        self, proxy_env, monkeypatch, doorkeeper
    ):
        doorkeeper.active(DIRECT_TOKEN, client_id=AGENT_APP, scope="view_issues")
        auth = _build(monkeypatch, doorkeeper, AGENT_APP)

        async with _Session(auth, DIRECT_TOKEN) as client:
            result = await client.call_tool("list_redmine_issues", {})

        assert result.data == {"bearer": DIRECT_TOKEN, "kind": "bearer"}

    async def test_proxy_token_reaches_redmine_as_upstream_token(
        self, proxy_env, monkeypatch, doorkeeper
    ):
        doorkeeper.active(
            PROXY_UPSTREAM_TOKEN, client_id=PROXY_UPSTREAM_APP, scope="view_issues"
        )
        auth = _build(monkeypatch, doorkeeper, AGENT_APP)
        token = await _mint_proxy_token(auth)

        async with _Session(auth, token) as client:
            result = await client.call_tool("list_redmine_issues", {})

        assert result.data == {"bearer": PROXY_UPSTREAM_TOKEN, "kind": "bearer"}

    async def test_read_only_direct_token_cannot_write(
        self, proxy_env, monkeypatch, doorkeeper
    ):
        """The agent's Redmine application holds read permissions only."""
        doorkeeper.active(
            DIRECT_TOKEN, client_id=AGENT_APP, scope="view_issues view_project"
        )
        auth = _build(monkeypatch, doorkeeper, AGENT_APP)

        async with _Session(auth, DIRECT_TOKEN) as client:
            names = {tool.name for tool in await client.list_tools()}
            denied = await client.call_tool(
                "create_redmine_issue",
                {"project_id": "p", "subject": "s"},
                raise_on_error=False,
            )
            allowed = await client.call_tool("list_redmine_issues", {})

        assert "list_redmine_issues" in names
        assert "create_redmine_issue" not in names
        payload = json.loads(denied.content[0].text)
        assert payload["code"] == "INSUFFICIENT_SCOPE"
        assert "add_issues" in payload["error"]
        assert allowed.data["bearer"] == DIRECT_TOKEN

    async def test_write_scope_on_direct_token_allows_write(
        self, proxy_env, monkeypatch, doorkeeper
    ):
        doorkeeper.active(
            DIRECT_TOKEN, client_id=AGENT_APP, scope="view_issues add_issues"
        )
        auth = _build(monkeypatch, doorkeeper, AGENT_APP)

        async with _Session(auth, DIRECT_TOKEN) as client:
            names = {tool.name for tool in await client.list_tools()}
            result = await client.call_tool(
                "create_redmine_issue", {"project_id": "p", "subject": "s"}
            )

        assert "create_redmine_issue" in names
        assert result.data == {"created": True}

    @pytest.mark.parametrize("with_sub", [True, False])
    async def test_same_caller_either_way(
        self, proxy_env, monkeypatch, doorkeeper, with_sub
    ):
        """A staged upload is bound to its caller, so both paths must name
        the same Redmine user, from ``sub`` or from /users/current.json."""
        sub = "42" if with_sub else None
        doorkeeper.active(PROXY_UPSTREAM_TOKEN, client_id=PROXY_UPSTREAM_APP, sub=sub)
        doorkeeper.active(DIRECT_TOKEN, client_id=AGENT_APP, sub=sub)

        # Redmine's /users/current.json, answering for whichever token the
        # request's client carries.
        users_by_token = {PROXY_UPSTREAM_TOKEN: 42, DIRECT_TOKEN: 42}
        lookups = []

        class _Users:
            def get(self, which):
                assert which == "current"
                bearer = _client.resolve_request_credential(strict=True).bearer
                lookups.append(bearer)
                return type("User", (), {"id": users_by_token[bearer]})()

        monkeypatch.setattr(
            _client,
            "_get_redmine_client",
            lambda: type("Redmine", (), {"user": _Users()})(),
        )

        auth = _build(monkeypatch, doorkeeper, AGENT_APP)
        proxy_token = await _mint_proxy_token(auth)

        owners = {}
        for label, token in (("proxy", proxy_token), ("direct", DIRECT_TOKEN)):
            async with _Session(auth, token) as client:
                result = await client.call_tool("get_current_user", {})
            owners[label] = result.data["owner"]

        assert owners == {"proxy": "redmine-user:42", "direct": "redmine-user:42"}
        if with_sub:
            assert lookups == []
        else:
            assert lookups == [PROXY_UPSTREAM_TOKEN, DIRECT_TOKEN]
