"""Optional encryption at rest for EventStorage (Cipher Protocol + lazy AES-256-GCM cipher).

Core imports stay stdlib-only: ``cryptography`` is imported lazily only when ``AesGcmCipher`` encrypts or decrypts.
Keys are loaded by environment variable name, never embedded in config files or logged.
"""

from __future__ import annotations

import base64
import binascii
import os
import re
from collections.abc import Mapping
from typing import Any, Protocol

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NONCE_LEN = 12
_TAG_LEN = 16
_KEY_LEN = 32


class Cipher(Protocol):
    """Authenticated byte cipher with associated data (AAD)."""

    def encrypt(self, plaintext: bytes, aad: bytes = b"") -> bytes: ...

    def decrypt(self, ciphertext: bytes, aad: bytes = b"") -> bytes: ...


def validate_key_env_name(key_env: str) -> str:
    """Validate that ``key_env`` is an environment variable name (never a raw key value)."""
    if not isinstance(key_env, str) or not _ENV_NAME.fullmatch(key_env):
        raise ValueError("key_env must be a valid environment variable name (letters, digits, underscores)")
    return key_env


def load_key_from_env(key_env: str, env: Mapping[str, str] | None = None) -> bytes:
    """Load and base64-decode a 32-byte key from the named environment variable. Never logs or echoes the value."""
    name = validate_key_env_name(key_env)
    source = os.environ if env is None else env
    raw = (source.get(name) or "").strip()
    if not raw:
        raise ValueError(f"encryption key env var {name!r} is not set")
    try:
        key = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"encryption key in {name!r} is not valid base64") from exc
    if len(key) != _KEY_LEN:
        raise ValueError(f"encryption key in {name!r} must decode to {_KEY_LEN} bytes")
    return key


class AesGcmCipher:
    """AES-256-GCM cipher importing ``cryptography`` lazily on first encrypt/decrypt."""

    def __init__(self, key: bytes) -> None:
        if not isinstance(key, (bytes, bytearray)) or len(key) != _KEY_LEN:
            raise ValueError(f"AES-256-GCM requires a {_KEY_LEN}-byte key")
        self._key = bytes(key)
        self._aesgcm: Any = None

    @classmethod
    def from_env(cls, key_env: str, env: Mapping[str, str] | None = None) -> AesGcmCipher:
        return cls(load_key_from_env(key_env, env))

    def _get_aesgcm(self) -> Any:
        if self._aesgcm is None:
            try:
                from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # pyright: ignore[reportMissingImports] - optional [crypto] extra
            except ImportError as exc:
                raise ImportError(
                    "cryptography is required for AesGcmCipher; install onmysayso-memory[crypto]"
                ) from exc
            self._aesgcm = AESGCM(self._key)
        return self._aesgcm

    def encrypt(self, plaintext: bytes, aad: bytes = b"") -> bytes:
        nonce = os.urandom(_NONCE_LEN)
        return nonce + self._get_aesgcm().encrypt(nonce, plaintext, aad)

    def decrypt(self, ciphertext: bytes, aad: bytes = b"") -> bytes:
        if len(ciphertext) < _NONCE_LEN + _TAG_LEN:
            raise ValueError("ciphertext too short")
        nonce, body = ciphertext[:_NONCE_LEN], ciphertext[_NONCE_LEN:]
        try:
            return bytes(self._get_aesgcm().decrypt(nonce, body, aad))
        except Exception as exc:  # InvalidTag from lazy cryptography import -> ValueError
            raise ValueError("decryption failed") from exc

    def __repr__(self) -> str:
        return "AesGcmCipher(<redacted>)"
