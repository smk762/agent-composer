"""Property tests for signed ingest (#145): ``sign_body``, ``verify_signature`` and ``_open_envelope`` in
``app.main``, and the two signed routes built on them.

The example tests sign one request and break it one way; these generate the request and the change. What
is signed verifies, and its nonce is claimed once. Any other timestamp, nonce, signature or body, whatever
text a header carries, is answered with a 401 (a 400 for a body or envelope that is signed but unreadable),
never with a server error, and claims no nonce.

No network and no nonce database: the store is a set, and the clock is fixed.
"""

import hashlib
import hmac
import json
import os
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("INGEST_NONCE_DB", os.path.join(tempfile.mkdtemp(prefix="ingest-test-"), "nonces.db"))

import conftest  # noqa: F401  hypothesis profiles (unittest does not load conftest.py itself)

with mock.patch.dict("os.environ", {"INGEST_SHARED_SECRET": "test-only-secret-0123456789abcdef"}):
    from app import main  # main refuses to import without a secret

from cryptography.fernet import Fernet
from fastapi import HTTPException
from fastapi.testclient import TestClient
from hypothesis import assume, example, given
from hypothesis import strategies as st

NOW = 1_700_000_000
SKEW = main.MAX_SKEW_S

ascii_text = st.text(st.characters(max_codepoint=0x7F), max_size=40)
# What a header can deliver: the server decodes its bytes as latin-1. any_text goes past that, short of lone
# surrogates, which no decoded header or JSON string field of a signed request reaches these functions with.
any_text = st.text(max_size=40)
header_text = st.text(st.characters(min_codepoint=0x20, max_codepoint=0xFF, exclude_characters="\x7f"), max_size=40)
bodies = st.binary(max_size=200)
in_window = st.integers(min_value=NOW - SKEW, max_value=NOW + SKEW)
# Spellings int() reads as the same number: each is signed as written.
timestamps = st.builds(lambda value, form: form.format(value), in_window,
                       st.sampled_from(["{}", "{}", "+{}", " {}", "{}\n", "0{}", "{:_}"]))
json_values = st.recursive(
    st.one_of(st.none(), st.booleans(), st.integers(), st.floats(allow_nan=False, allow_infinity=False),
              st.text(max_size=20)),
    lambda inner: st.one_of(st.lists(inner, max_size=4), st.dictionaries(st.text(max_size=8), inner, max_size=4)),
    max_leaves=12,
)


class RecordingStore:
    """The nonce store as a set: enough for verify_signature, and it shows what was claimed."""

    def __init__(self) -> None:
        self.claimed: dict[str, int] = {}

    def claim_or_reject(self, nonce: str, ts: int) -> None:
        if nonce in self.claimed:
            raise ValueError("Nonce already used")
        self.claimed[nonce] = ts


def _reference_signature(ts: str, nonce: str, body: bytes) -> str:
    """The documented signature, written out again: HMAC-SHA256(sha256(secret), "{ts}.{nonce}.{sha256(body)}")."""
    key = hashlib.sha256(main.SHARED_SECRET.encode()).digest()
    message = f"{ts}.{nonce}.{hashlib.sha256(body).hexdigest()}".encode("ascii")
    return hmac.new(key, message, hashlib.sha256).hexdigest()


class Signing(unittest.TestCase):
    def setUp(self) -> None:
        self.store = RecordingStore()
        for patch in (mock.patch.object(main, "_nonce_store", self.store),
                      mock.patch.object(main.time, "time", lambda: NOW)):
            patch.start()
            self.addCleanup(patch.stop)

    def _refused(self, ts, nonce, signature, body, claimed_before) -> None:
        with self.assertRaises(HTTPException) as caught:
            main.verify_signature(ts, nonce, signature, body)
        self.assertEqual(caught.exception.status_code, 401, caught.exception.detail)
        self.assertEqual(self.store.claimed, claimed_before, "a refused request claimed a nonce")

    @given(ts=timestamps, nonce=ascii_text, body=bodies)
    def test_what_is_signed_verifies_once(self, ts, nonce, body) -> None:
        self.store.claimed.clear()
        signature = main.sign_body(ts, nonce, body)
        self.assertEqual(signature, _reference_signature(ts, nonce, body))
        main.verify_signature(ts, nonce, signature, body)
        self.assertEqual(self.store.claimed, {nonce: int(ts)})
        self._refused(ts, nonce, signature, body, {nonce: int(ts)})  # the same request again is a replay

    @given(ts=timestamps, nonce=ascii_text, body=bodies, data=st.data())
    @example(ts=str(NOW), nonce="n", body=b"{}", data=None)
    def test_any_change_to_a_signed_request_is_a_401(self, ts, nonce, body, data) -> None:
        self.store.claimed.clear()
        signature = main.sign_body(ts, nonce, body)
        if data is None:  # the pinned example: a timestamp int() reads but ASCII can't hold
            changed = ("\xa0" + ts, nonce, signature, body)
        else:
            which = data.draw(st.sampled_from(["ts", "nonce", "signature", "body"]))
            other_ts = st.one_of(timestamps, any_text, st.sampled_from(["\xa0" + ts, ts + "\x85", " " + ts, ts + "0"]),
                                 st.integers().map(str))
            other_signature = st.one_of(any_text, st.sampled_from([signature.upper(), signature + " ", signature[:-1],
                                                                   signature + "é", "\xa0" + signature]))
            changed = (
                data.draw(other_ts) if which == "ts" else ts,
                data.draw(st.one_of(any_text, st.sampled_from([nonce + ".", nonce + "é", nonce + " "])))
                if which == "nonce" else nonce,
                data.draw(other_signature) if which == "signature" else signature,
                data.draw(bodies) if which == "body" else body,
            )
            assume(changed != (ts, nonce, signature, body))
        self._refused(*changed, claimed_before={})

    @given(ts=st.one_of(any_text, header_text, timestamps), nonce=st.one_of(any_text, header_text),
           signature=st.one_of(any_text, header_text), body=bodies)
    @example(ts="\xa01700000000", nonce="n", signature="s", body=b"")  # int() reads it, ASCII can't hold it
    @example(ts="1700000000", nonce="é", signature="s", body=b"")
    @example(ts="1700000000", nonce="n", signature="é", body=b"")
    @example(ts="9" * 5000, nonce="n", signature="s", body=b"")
    def test_no_headers_verify_without_the_secret_and_none_is_a_server_error(self, ts, nonce, signature, body) -> None:
        self.store.claimed.clear()
        self._refused(ts, nonce, signature, body, claimed_before={})

    @given(ts=st.builds(lambda past, sign: NOW + sign * (SKEW + past), st.one_of(st.integers(min_value=1, max_value=5),
                                                                              st.integers(min_value=1)),
                        st.sampled_from([1, -1])).map(str), nonce=ascii_text, body=bodies)
    @example(ts=str(NOW + SKEW + 1), nonce="n", body=b"")
    @example(ts=str(NOW - SKEW - 1), nonce="n", body=b"")
    def test_a_signed_request_outside_the_time_window_is_a_401(self, ts, nonce, body) -> None:
        self.store.claimed.clear()
        self._refused(ts, nonce, main.sign_body(ts, nonce, body), body, claimed_before={})


class Envelope(unittest.TestCase):
    @given(value=json_values)
    def test_what_is_encrypted_opens_as_the_same_object(self, value) -> None:
        token = main._fernet().encrypt(json.dumps(value).encode("utf-8")).decode("ascii")
        self.assertEqual(main._open_envelope(token), value)

    @given(plaintext=st.one_of(st.binary(max_size=60), json_values.map(lambda v: json.dumps(v).encode()),
                               st.text(max_size=30).map(lambda t: t.encode("utf-8"))))
    @example(plaintext=b"[" * 100_000)  # JSON nested too deep to read
    @example(plaintext=b"\xff")
    @example(plaintext=b"")
    def test_an_envelope_that_does_not_hold_json_is_a_400(self, plaintext) -> None:
        try:
            want = json.loads(plaintext.decode("utf-8"))
        except (ValueError, RecursionError):
            want = None
            readable = False
        else:
            readable = True
        token = main._fernet().encrypt(plaintext).decode("ascii")
        if readable:
            self.assertEqual(json.dumps(main._open_envelope(token)), json.dumps(want))
            return
        with self.assertRaises(HTTPException) as caught:
            main._open_envelope(token)
        self.assertEqual(caught.exception.status_code, 400)

    @given(token=st.one_of(any_text, st.none(), st.integers(), st.binary(max_size=20), st.lists(st.text(max_size=5)),
                           json_values), value=json_values, data=st.data())
    def test_any_other_token_is_a_400(self, token, value, data) -> None:
        good = main._fernet().encrypt(json.dumps(value).encode("utf-8")).decode("ascii")
        other_key = Fernet(Fernet.generate_key()).encrypt(b"{}").decode("ascii")
        too_old = main._fernet().encrypt_at_time(b"{}", int(time.time()) - SKEW - 60).decode("ascii")
        position = data.draw(st.integers(min_value=0, max_value=len(good) - 1))
        swapped = "B" if good[position] != "B" else "C"
        changed = good[:position] + swapped + good[position + 1:]
        candidates = [token, other_key, too_old, good[:-8], good + "\ud800", good + "é", good.encode("ascii")]
        # One changed character: only the last one can leave the same bytes (base64 padding bits).
        if position < len(good) - 4:
            candidates.append(changed)
        for candidate in candidates:
            with self.assertRaises(HTTPException, msg=repr(candidate)) as caught:
                main._open_envelope(candidate)
            self.assertEqual(caught.exception.status_code, 400)


def _post(route: str, body: bytes, ts, nonce, signature, *, require_encryption: bool = False):
    """POST with the three signing headers as raw bytes, the way they arrive off the wire."""
    headers = [(b"X-Timestamp", ts), (b"X-Nonce", nonce), (b"X-Signature", signature),
               (b"Content-Type", b"application/json")]
    with mock.patch.object(main, "REQUIRE_ENCRYPTION", require_encryption), \
            mock.patch.object(main, "ingest_docs") as ingest, mock.patch.object(main, "delete_docs") as delete:
        # Default is raise_server_exceptions=True: an unhandled fault must fail the test, not
        # come back as a 500 that a rejection assertion could mistake for a deliberate refusal.
        response = TestClient(main.app, raise_server_exceptions=True).post(route, content=body, headers=headers)
    ingest.assert_not_called()
    delete.assert_not_called()
    return response


class SignedRoutes(unittest.TestCase):
    def setUp(self) -> None:
        self.store = RecordingStore()
        patch = mock.patch.object(main, "_nonce_store", self.store)
        patch.start()
        self.addCleanup(patch.stop)

    @given(route=st.sampled_from(["/ingest", "/delete"]), ts=st.one_of(header_text, timestamps), nonce=header_text,
           signature=header_text, body=bodies, signed_part=st.sampled_from(["none", "ts", "ts+nonce"]))
    @example(route="/ingest", ts="\xa0{now}", nonce="n", signature="s", body=b"{}", signed_part="none")
    @example(route="/ingest", ts="{now}", nonce="é", signature="s", body=b"{}", signed_part="none")
    @example(route="/delete", ts="{now}", nonce="n", signature="é", body=b"{}", signed_part="none")
    def test_headers_that_do_not_verify_are_a_401_whatever_text_they_carry(self, route, ts, nonce, signature, body,
                                                                         signed_part) -> None:
        now = int(main.time.time())
        ts = ts.replace("{now}", str(now))
        if signed_part != "none":  # a real timestamp (and nonce), so the request gets as far as the signature
            ts = str(now)
            nonce = nonce if signed_part == "ts" else "nonce-1"
        assume(not (ts.isascii() and nonce.isascii()) or signature.strip() != main.sign_body(ts, nonce, body))
        self.store.claimed.clear()
        response = _post(route, body, *(value.encode("latin-1") for value in (ts, nonce, signature)))
        self.assertEqual(response.status_code, 401, response.text)
        self.assertEqual(self.store.claimed, {})

    @given(route=st.sampled_from(["/ingest", "/delete"]), require_encryption=st.booleans(), nonce=st.uuids().map(str),
           body=st.one_of(bodies, json_values.filter(lambda v: not isinstance(v, dict)).map(lambda v: json.dumps(v).encode()),
                          st.fixed_dictionaries({"token": st.one_of(any_text.filter(str.isprintable), json_values)})
                          .map(lambda v: json.dumps(v).encode())))
    @example(route="/ingest", require_encryption=False, nonce="n", body=b'{"token": "' + b"A" * 64 + b'"}')
    @example(route="/ingest", require_encryption=True, nonce="n", body=b"{}")
    @example(route="/delete", require_encryption=False, nonce="n", body=b"[" * 100_000)
    def test_a_signed_body_that_is_not_a_request_is_refused_and_never_a_server_error(self, route, require_encryption,
                                                                                   nonce, body) -> None:
        self.store.claimed.clear()
        ts = str(int(main.time.time()))
        signature = main.sign_body(ts, nonce, body)
        response = _post(route, body, ts.encode(), nonce.encode(), signature.encode(),
                         require_encryption=require_encryption)
        # 400: not JSON, not an object, or a bad envelope. 422: an object that is not this route's request.
        self.assertIn(response.status_code, (400,) if require_encryption else (400, 422), response.text)
        self.assertEqual(self.store.claimed, {nonce: int(ts)})  # it was signed: its nonce is spent

    def test_a_handler_crash_is_raised_not_hidden_as_a_response(self) -> None:
        # A fault before verification must not look like a rejection. With
        # raise_server_exceptions=False, TestClient turns this into HTTP 500 and _post returns it.
        ts = str(int(main.time.time()))
        nonce = "crash-before-verify"
        body = b"{}"
        signature = main.sign_body(ts, nonce, body)
        with mock.patch.object(main, "verify_signature", side_effect=RuntimeError("handler crashed")):
            with self.assertRaises(RuntimeError) as caught:
                _post("/ingest", body, ts.encode(), nonce.encode(), signature.encode())
        self.assertEqual(str(caught.exception), "handler crashed")


if __name__ == "__main__":
    unittest.main()
