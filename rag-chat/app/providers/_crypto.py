"""Symmetric encryption helpers for provider API keys stored at rest.

Uses Fernet (AES-128-CBC + HMAC-SHA256) via the ``cryptography`` library.
The encryption key is derived from PROVIDER_ENCRYPTION_KEY env var using
PBKDF2 so operators can use a human-readable passphrase.

Token formats:

- ``v2:<salt>:<fernet>`` (written now): the Fernet key is PBKDF2 of the passphrase with a
  random 16-byte salt of its own, so no table precomputed for one salt covers another record
  or deployment. Derived keys are cached (bounded) per passphrase and salt, so a key read on
  every provider call costs one PBKDF2, not one per call.
- ``gAAAAA…`` (a bare Fernet token, written before v2): the key is PBKDF2 with the static salt
  ``rag-chat-provider-keys``. Still read; saving the key again, or
  ``python -m app.providers.reencrypt_keys --apply``, rewrites it as v2.

Fails closed: with no PROVIDER_ENCRYPTION_KEY a key is refused, never stored
as reversible base64. A key that is set but can't be used (``cryptography``
missing) is an error, never a silent downgrade.

Base64 values written by older versions (un-prefixed, or ``plain:``-prefixed from the
retired ALLOW_PLAINTEXT_PROVIDER_KEYS opt-in) are not encrypted, so they are not used:
``decrypt_value`` refuses them. Only ``reencrypt_keys`` reads them (``read_unencrypted``),
to encrypt them; startup logs how many are left.
"""

import base64
import binascii
import logging
import os
import re
import secrets
import threading
from collections import OrderedDict
from typing import Optional

log = logging.getLogger("rag-chat.crypto")

PLAIN_PREFIX = "plain:"
V2_PREFIX = "v2:"
_SALT_BYTES = 16
_LEGACY_SALT = b"rag-chat-provider-keys"
_ITERATIONS = 480_000
_V2_CACHE_MAX = 64
# Every Fernet token starts with version byte 0x80, i.e. "gAAAAA" in urlsafe base64. The old
# format was base64 of ASCII text, which can never start with "g" (a byte >= 0x80).
_FERNET_PREFIX = "gAAAAA"
_URLSAFE_B64_RE = re.compile(r"^(?:[A-Za-z0-9_-]{4})*(?:[A-Za-z0-9_-]{2}==|[A-Za-z0-9_-]{3}=)?\Z")

_FERNET = None  # the legacy (static-salt) Fernet, cached for _FERNET_FOR
_FERNET_FOR: Optional[str] = None
_V2_FERNETS: "OrderedDict[tuple[str, bytes], object]" = OrderedDict()  # (passphrase, salt) -> Fernet
_V2_LOCK = threading.Lock()


class ProviderKeyEncryptionError(RuntimeError):
    """A provider key can't be stored (or read) encrypted, and plaintext isn't allowed."""


def _passphrase() -> str:
    """PROVIDER_ENCRYPTION_KEY, or "" (which every caller refuses) when it is unset or only whitespace."""
    raw = os.getenv("PROVIDER_ENCRYPTION_KEY", "")
    return raw if raw.strip() else ""


def _derive(raw: str, salt: bytes):
    """The Fernet for passphrase *raw* and *salt* (PBKDF2-SHA256, 480k iterations).

    Raises ProviderKeyEncryptionError when ``cryptography`` is missing: the operator asked
    for encryption, so it is never silently skipped."""
    try:
        from cryptography.fernet import Fernet
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    except ImportError as exc:
        raise ProviderKeyEncryptionError(
            "PROVIDER_ENCRYPTION_KEY is set but the cryptography package is not installed; "
            "refusing to handle provider keys unencrypted"
        ) from exc
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=_ITERATIONS)
    return Fernet(base64.urlsafe_b64encode(kdf.derive(raw.encode())))


def _get_fernet():
    """The legacy (static-salt) Fernet for PROVIDER_ENCRYPTION_KEY, cached; None when no key is
    set. Reads ``gAAAAA…`` tokens written before v2, and is the startup check's probe.

    A key that is set but unusable raises: the operator asked for encryption."""
    global _FERNET, _FERNET_FOR
    raw = _passphrase()
    if not raw:
        return None
    if _FERNET is not None and _FERNET_FOR == raw:
        return _FERNET
    _FERNET, _FERNET_FOR = _derive(raw, _LEGACY_SALT), raw
    return _FERNET


def _v2_fernet(raw: str, salt: bytes):
    """The Fernet for *raw* and a v2 record's *salt*, from a small LRU cache."""
    key = (raw, salt)
    with _V2_LOCK:
        if key in _V2_FERNETS:
            _V2_FERNETS.move_to_end(key)
            return _V2_FERNETS[key]
    f = _derive(raw, salt)
    with _V2_LOCK:
        _V2_FERNETS[key] = f
        _V2_FERNETS.move_to_end(key)
        while len(_V2_FERNETS) > _V2_CACHE_MAX:
            _V2_FERNETS.popitem(last=False)
    return f


def check_provider_encryption() -> None:
    """Startup check: raise if a configured key can't be used; log loudly if keys can't be saved."""
    if _get_fernet() is not None:
        return
    log.error(
        "PROVIDER_ENCRYPTION_KEY is not set: saving a provider API key will be refused. Set it to "
        "enable provider keys."
    )


def encrypt_value(plaintext: str) -> str:
    """Encrypt a string value, returning a storable token.

    Raises ProviderKeyEncryptionError when it can't be encrypted: never stored as plaintext."""
    raw = _passphrase()
    if not raw:
        raise ProviderKeyEncryptionError(
            "PROVIDER_ENCRYPTION_KEY is not set, so provider API keys can't be stored encrypted. "
            "Set it to save provider keys."
        )
    salt = secrets.token_bytes(_SALT_BYTES)
    token = _v2_fernet(raw, salt).encrypt(plaintext.encode()).decode()
    return f"{V2_PREFIX}{base64.urlsafe_b64encode(salt).decode()}:{token}"


def is_current(token: Optional[str]) -> bool:
    """Whether a stored value is already in the current (v2) format."""
    return bool(token) and token.startswith(V2_PREFIX)


def _decrypt_v2(token: str) -> Optional[str]:
    raw = _passphrase()
    if not raw:
        log.error("A provider API key is encrypted but PROVIDER_ENCRYPTION_KEY is not set")
        return None
    salt_b64, sep, fernet_token = token[len(V2_PREFIX):].partition(":")
    try:
        salt = base64.urlsafe_b64decode(salt_b64.encode())
    except (binascii.Error, ValueError):
        salt = b""
    if not sep or len(salt) != _SALT_BYTES or not fernet_token:
        log.error("A stored provider API key is malformed; re-save it")
        return None
    try:
        return _v2_fernet(raw, salt).decrypt(fernet_token.encode()).decode()
    except ProviderKeyEncryptionError:
        raise
    except Exception:
        log.error("Failed to decrypt provider API key (wrong PROVIDER_ENCRYPTION_KEY?)")
        return None


def is_unencrypted(token: Optional[str]) -> bool:
    """Whether a stored value is base64 from an older version: readable by anyone who has the database."""
    return bool(token) and not token.startswith((V2_PREFIX, _FERNET_PREFIX))


def read_unencrypted(value: str) -> Optional[str]:
    """Decode a ``plain:``/legacy base64 value, for ``reencrypt_keys`` only; None when it doesn't
    decode (never the raw stored value, which would be encrypted as if it were the key)."""
    if value.startswith(PLAIN_PREFIX):
        value = value[len(PLAIN_PREFIX):]
    if not value or not _URLSAFE_B64_RE.fullmatch(value):
        log.error("A stored provider API key could not be decoded; re-save it")
        return None
    try:
        text = base64.urlsafe_b64decode(value.encode()).decode()
    except (binascii.Error, UnicodeDecodeError, ValueError):
        text = ""
    if not text:
        log.error("A stored provider API key could not be decoded; re-save it")
        return None
    return text


def decrypt_value(token: str) -> Optional[str]:
    """Decrypt a previously encrypted token back to plaintext; None for one that isn't encrypted."""
    if not token:
        return None
    if is_unencrypted(token):
        log.error("A stored provider API key is not encrypted, so it is not used: run "
                  "`python -m app.providers.reencrypt_keys --apply`, or save the key again")
        return None
    if token.startswith(V2_PREFIX):
        return _decrypt_v2(token)
    f = _get_fernet()  # written before v2: the static salt
    if f is None:
        log.error("A provider API key is encrypted but PROVIDER_ENCRYPTION_KEY is not set")
        return None
    try:
        return f.decrypt(token.encode()).decode()
    except Exception:
        log.error("Failed to decrypt provider API key (wrong PROVIDER_ENCRYPTION_KEY?)")
        return None
