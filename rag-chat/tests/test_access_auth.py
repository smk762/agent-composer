"""Cloudflare Access identity comes only from a verified Access JWT. No network."""

import io
import json
import time
import unittest
from unittest.mock import patch

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app import auth
from app.db import get_db

TEAM = "team.cloudflareaccess.com"
AUD = "aud-tag-123"
_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class _SigningKey:
    key = _KEY.public_key()


class _FakeJwks:
    def get_signing_key_from_jwt(self, token):
        return _SigningKey()


def _token(key=_KEY, **overrides) -> str:
    now = int(time.time())
    claims = {"email": "alice@example.com", "aud": [AUD], "iss": f"https://{TEAM}",
              "iat": now, "exp": now + 300}
    claims.update(overrides)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": "k1"})


class AccessAuthTest(unittest.TestCase):
    def setUp(self) -> None:
        async def no_db():
            yield None

        app = FastAPI()

        @app.get("/me")
        async def me(ctx=Depends(auth.require_user)):
            return {"user": ctx.user_id, "via": ctx.via}

        @app.post("/me")
        async def change_me(ctx=Depends(auth.require_user)):
            return {"user": ctx.user_id, "via": ctx.via}

        app.dependency_overrides[get_db] = no_db
        self.client = TestClient(app)
        for name, value in (("DEV_AUTH_BYPASS", False), ("CF_ACCESS_TEAM_DOMAIN", TEAM),
                            ("CF_ACCESS_AUD", AUD)):
            p = patch.object(auth, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(auth, "_jwks_client", lambda team: _FakeJwks())
        p.start()
        self.addCleanup(p.stop)

    def _get(self, **headers):
        return self.client.get("/me", headers=headers)

    def test_email_header_alone_is_rejected(self) -> None:
        r = self._get(**{"Cf-Access-Authenticated-User-Email": "victim@example.com"})
        self.assertEqual(r.status_code, 401)

    def test_valid_token_sets_user_from_claim_not_header(self) -> None:
        r = self._get(**{"Cf-Access-Jwt-Assertion": _token(),
                         "Cf-Access-Authenticated-User-Email": "victim@example.com"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"user": "alice@example.com", "via": "access"})

    def test_cookie_token_is_accepted(self) -> None:
        self.client.cookies.set("CF_Authorization", _token())
        self.assertEqual(self._get().json()["user"], "alice@example.com")

    def test_a_cross_site_post_cannot_ride_the_access_session(self) -> None:
        # pack-agent-composer-185c1c3e06: Cloudflare turns the browser's cookie into the header, so
        # neither form of the identity shows that our own page sent the request.
        for name, identity in (("header", {"Cf-Access-Jwt-Assertion": _token()}),
                               ("cookie", {"Cookie": f"CF_Authorization={_token()}"})):
            for forged in (
                {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},  # a plain cross-site form
                {"Origin": "https://evil.example", "X-Requested-With": "XMLHttpRequest"},
                {},
            ):
                with self.subTest(identity=name, forged=forged):
                    self.assertEqual(self.client.post("/me", headers={**identity, **forged}).status_code, 403)
            ours = {"X-Requested-With": "XMLHttpRequest", "Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"}
            r = self.client.post("/me", headers={**identity, **ours})
            self.assertEqual((r.status_code, r.json()), (200, {"user": "alice@example.com", "via": "access"}))
            self.assertEqual(self.client.get("/me", headers=identity).status_code, 200)

    def test_bad_tokens_are_rejected(self) -> None:
        bad = {
            "wrong signer": _token(key=_OTHER_KEY),
            "wrong aud": _token(aud=["other"]),
            "wrong iss": _token(iss="https://evil.cloudflareaccess.com"),
            "expired": _token(exp=int(time.time()) - 3600),
            "no email": _token(email=None),
            "garbage": "not.a.jwt",
        }
        for label, token in bad.items():
            with self.subTest(label):
                self.assertEqual(self._get(**{"Cf-Access-Jwt-Assertion": token}).status_code, 401)

    def test_unconfigured_access_refuses_tokens(self) -> None:
        with patch.object(auth, "CF_ACCESS_AUD", ""):
            self.assertEqual(self._get(**{"Cf-Access-Jwt-Assertion": _token()}).status_code, 401)

    def test_no_credentials_is_401(self) -> None:
        self.assertEqual(self._get().status_code, 401)

    def test_dev_bypass_does_not_trust_an_arbitrary_x_dev_user(self) -> None:
        with patch.object(auth, "DEV_AUTH_BYPASS", True), patch.object(auth, "DEV_DEFAULT_USER", "dev@x"), \
                patch.object(auth, "DEV_AUTH_USERS", frozenset({"tester@x"}), create=True):
            self.assertEqual(self._get().json(), {"user": "dev@x", "via": "dev"})
            self.assertEqual(self._get(**{"X-Dev-User": "tester@x"}).json(), {"user": "tester@x", "via": "dev"})
            # Naming any other (e.g. a real) user is refused, not honoured.
            r = self._get(**{"X-Dev-User": "alice@example.com"})
            self.assertEqual(r.status_code, 403)

    def test_x_dev_user_is_ignored_without_the_bypass(self) -> None:
        self.assertEqual(self._get(**{"X-Dev-User": "dev@example.com"}).status_code, 401)

    def test_dev_bypass_ignores_unverifiable_access_credentials(self) -> None:
        with patch.object(auth, "DEV_AUTH_BYPASS", True), patch.object(auth, "CF_ACCESS_AUD", ""):
            self.client.cookies.set("CF_Authorization", _token())
            r = self._get()
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["via"], "dev")
        # Each case below tests one credential source: the cookie above would be valid now.
        self.client.cookies.clear()
        with patch.object(auth, "DEV_AUTH_BYPASS", True):
            r = self._get(**{"Cf-Access-Jwt-Assertion": _token(key=_OTHER_KEY)})
            self.assertEqual(r.json()["via"], "dev")
            # A valid token still wins over the dev user.
            r = self._get(**{"Cf-Access-Jwt-Assertion": _token()})
            self.assertEqual(r.json(), {"user": "alice@example.com", "via": "access"})

    def test_certs_fetch_failure_is_a_401_not_a_500(self) -> None:
        # PyJWT wraps URL errors, but not e.g. a JWKS body that isn't JSON or a socket error.
        for exc in (ValueError("Expecting value: line 1 column 1"), ConnectionResetError("reset")):
            class _BrokenJwks:
                def get_signing_key_from_jwt(self, token, exc=exc):
                    raise exc

            with self.subTest(exc=type(exc).__name__), \
                    patch.object(auth, "_jwks_client", lambda team: _BrokenJwks()):
                client = TestClient(self.client.app, raise_server_exceptions=False)
                r = client.get("/me", headers={"Cf-Access-Jwt-Assertion": _token()})
                self.assertEqual(r.status_code, 401)


class JwksFetchTest(unittest.TestCase):
    """The real PyJWKClient behind the route; only its HTTP fetch is faked."""

    def test_unknown_kids_do_not_each_fetch_the_certs(self) -> None:
        # pack-agent-composer-fc5b3f1cde (CVE-2026-101917): anyone can send a token with a made-up
        # kid, and each one used to cost a fetch of the team's certs.
        certs = {"keys": [{**json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(_KEY.public_key())),
                           "kid": "k1", "use": "sig", "alg": "RS256"}]}
        fetched = []

        def fake_open(opener, request, *args, **kwargs):
            fetched.append(request.full_url)
            return io.BytesIO(json.dumps(certs).encode())

        async def no_db():
            yield None

        app = FastAPI()

        @app.get("/me")
        async def me(ctx=Depends(auth.require_user)):
            return {"user": ctx.user_id}

        app.dependency_overrides[get_db] = no_db
        client = TestClient(app)
        auth._jwks_client.cache_clear()
        self.addCleanup(auth._jwks_client.cache_clear)
        now = int(time.time())
        claims = {"email": "alice@example.com", "aud": [AUD], "iss": f"https://{TEAM}", "iat": now, "exp": now + 300}
        with patch.object(auth, "DEV_AUTH_BYPASS", False), patch.object(auth, "CF_ACCESS_TEAM_DOMAIN", TEAM), \
                patch.object(auth, "CF_ACCESS_AUD", AUD), \
                patch("urllib.request.OpenerDirector.open", fake_open):
            for i in range(10):
                token = jwt.encode(claims, _OTHER_KEY, algorithm="RS256", headers={"kid": f"made-up-{i}"})
                self.assertEqual(client.get("/me", headers={"Cf-Access-Jwt-Assertion": token}).status_code, 401)
            self.assertLessEqual(len(fetched), 2, f"{len(fetched)} fetches for 10 unknown kids")
            # A token signed with a published key still gets in.
            self.assertEqual(client.get("/me", headers={"Cf-Access-Jwt-Assertion": _token()}).json(),
                             {"user": "alice@example.com"})

    def test_a_failing_certs_endpoint_is_not_retried_for_every_token(self) -> None:
        # PyJWT >= 2.14 fetches under one lock, so a retry per made-up kid queues every other login.
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(_KEY.public_key()))
        certs = {"keys": [{**jwk, "kid": kid, "use": "sig", "alg": "RS256"} for kid in ("k0", "k1")]}
        timeouts = []
        down = False

        def fake_open(opener, request, data=None, timeout=None):
            timeouts.append(timeout)
            if down:
                raise TimeoutError("certs endpoint hangs")
            return io.BytesIO(json.dumps(certs).encode())

        now = int(time.time())
        claims = {"email": "alice@example.com", "aud": [AUD], "iss": f"https://{TEAM}", "iat": now, "exp": now + 300}

        def verify(kid, key=_KEY):
            token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": kid})
            return auth.verify_access_jwt(token, team_domain=TEAM, audience=AUD)

        auth._jwks_client.cache_clear()
        self.addCleanup(auth._jwks_client.cache_clear)
        clock = [1000.0]
        with patch("urllib.request.OpenerDirector.open", fake_open), \
                patch("time.monotonic", lambda: clock[0]):
            verify("k0")
            clock[0] += 60  # past PyJWT's cooldown after a successful fetch
            down = True
            timeouts.clear()
            for i in range(10):
                with self.assertRaises(jwt.PyJWTError):
                    verify(f"made-up-{i}", _OTHER_KEY)
            self.assertEqual(len(timeouts), 1, f"{len(timeouts)} fetches for 10 unknown kids")
            self.assertEqual(timeouts, [auth._CERTS_TIMEOUT_S])
            # A published key that no login has used yet still comes from the cached set.
            self.assertEqual(verify("k1"), "alice@example.com")
            # Once the endpoint is back and the wait is over, a rotated-in key is picked up.
            down = False
            certs["keys"].append({**certs["keys"][0], "kid": "k2"})
            clock[0] += auth._CERTS_RETRY_AFTER_S + 1
            self.assertEqual(verify("k2"), "alice@example.com")


class DevBypassWithAccessTest(unittest.TestCase):
    """DEV_AUTH_BYPASS is ignored (with an error log) on an instance configured for Access."""

    def test_bypass_is_ignored_when_access_is_configured(self) -> None:
        from app.config import _resolve_dev_bypass

        for team, aud in ((TEAM, AUD), (TEAM, ""), ("", AUD)):
            with self.subTest(team=team, aud=aud), self.assertLogs("rag-chat", level="ERROR"):
                self.assertFalse(_resolve_dev_bypass(True, team, aud))

    def test_bypass_stands_without_access(self) -> None:
        from app.config import _resolve_dev_bypass

        self.assertTrue(_resolve_dev_bypass(True, "", ""))
        self.assertFalse(_resolve_dev_bypass(False, TEAM, AUD))

    def test_config_wires_the_check(self) -> None:
        import os
        import subprocess
        import sys

        env = {**os.environ, "DEV_AUTH_BYPASS": "1", "CF_ACCESS_TEAM_DOMAIN": TEAM, "CF_ACCESS_AUD": AUD}
        out = subprocess.run([sys.executable, "-c", "import app.config as c; print(c.DEV_AUTH_BYPASS)"],
                             env=env, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "False")

    def test_team_domain_is_a_bare_host_whatever_the_scheme(self) -> None:
        # pack-agent-composer-6d4edc9854: only "https://" was stripped, so http:// or a path stayed.
        import os
        import subprocess
        import sys

        for raw in ("http://team.cloudflareaccess.com", "https://team.cloudflareaccess.com/",
                    "team.cloudflareaccess.com/cdn-cgi/access", " https://Team.cloudflareaccess.com/x "):
            env = {**os.environ, "CF_ACCESS_TEAM_DOMAIN": raw}
            out = subprocess.run([sys.executable, "-c", "import app.config as c; print(c.CF_ACCESS_TEAM_DOMAIN)"],
                                 env=env, capture_output=True, text=True, check=True)
            self.assertEqual(out.stdout.strip(), "team.cloudflareaccess.com", raw)


if __name__ == "__main__":
    unittest.main()
