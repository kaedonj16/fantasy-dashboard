"""Sign in with Apple: server-side identity-token verification.

The native shell obtains an Apple identity token from the platform plugin and
POSTs it to ``/auth/apple/native``. This module verifies that token against
Apple's published JWKS before any account is touched:

- signature: RS256 against the Apple key named by the token's ``kid``
  (keys fetched from https://appleid.apple.com/auth/keys, cached 24h)
- ``iss`` must be ``https://appleid.apple.com``
- ``aud`` must equal ``APPLE_CLIENT_ID`` (the Services ID / bundle id the
  token was issued for -- set at enrollment time; until then the route that
  calls this is disabled)
- ``exp`` must be in the future and ``sub`` present

Verification is implemented with ``cryptography`` (already a pinned
dependency) rather than a new JWT library. Raises :class:`AppleAuthError` on
any failure; callers must not distinguish failure modes to the client.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import time
from typing import Optional

logger = logging.getLogger(__name__)

APPLE_ISSUER = "https://appleid.apple.com"
APPLE_JWKS_URL = "https://appleid.apple.com/auth/keys"
_JWKS_CACHE_TTL = 24 * 3600

_jwks_cache: dict = {"fetched_at": 0.0, "keys": {}}


class AppleAuthError(ValueError):
    """Raised when an Apple identity token fails verification."""


def apple_configured() -> bool:
    return bool(os.environ.get("APPLE_CLIENT_ID"))


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def _fetch_jwks(force: bool = False) -> dict:
    """Return ``{kid: jwk}`` from Apple's JWKS endpoint, cached for 24h."""
    now = time.time()
    if (
        not force
        and _jwks_cache["keys"]
        and now - _jwks_cache["fetched_at"] < _JWKS_CACHE_TTL
    ):
        return _jwks_cache["keys"]
    import requests

    resp = requests.get(APPLE_JWKS_URL, timeout=10)
    resp.raise_for_status()
    keys = {k["kid"]: k for k in resp.json().get("keys", []) if k.get("kid")}
    if not keys:
        raise AppleAuthError("Apple JWKS returned no keys")
    _jwks_cache["keys"] = keys
    _jwks_cache["fetched_at"] = now
    return keys


def _rsa_public_key(jwk: dict):
    from cryptography.hazmat.primitives.asymmetric import rsa

    n = int.from_bytes(_b64url_decode(jwk["n"]), "big")
    e = int.from_bytes(_b64url_decode(jwk["e"]), "big")
    return rsa.RSAPublicNumbers(e, n).public_key()


def verify_apple_identity_token(
    identity_token: str, *, expected_audience: Optional[str] = None
) -> dict:
    """Verify an Apple identity token and return its claims.

    ``expected_audience`` defaults to the ``APPLE_CLIENT_ID`` env var.
    Raises :class:`AppleAuthError` on any verification failure.
    """
    audience = expected_audience or os.environ.get("APPLE_CLIENT_ID") or ""
    if not audience:
        raise AppleAuthError("APPLE_CLIENT_ID is not configured")
    if not identity_token or identity_token.count(".") != 2:
        raise AppleAuthError("Malformed identity token")
    header_b64, payload_b64, signature_b64 = identity_token.split(".")
    try:
        header = json.loads(_b64url_decode(header_b64))
        claims = json.loads(_b64url_decode(payload_b64))
        signature = _b64url_decode(signature_b64)
    except Exception as exc:
        raise AppleAuthError("Undecodable identity token") from exc
    if header.get("alg") != "RS256":
        raise AppleAuthError("Unexpected token alg")

    kid = header.get("kid")
    keys = _fetch_jwks()
    jwk = keys.get(kid)
    if jwk is None:
        # Key rotation: refetch once before giving up.
        jwk = _fetch_jwks(force=True).get(kid)
    if jwk is None:
        raise AppleAuthError("Unknown token kid")

    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    try:
        _rsa_public_key(jwk).verify(
            signature,
            f"{header_b64}.{payload_b64}".encode(),
            padding.PKCS1v15(),
            hashes.SHA256(),
        )
    except InvalidSignature as exc:
        raise AppleAuthError("Bad token signature") from exc

    if claims.get("iss") != APPLE_ISSUER:
        raise AppleAuthError("Bad token issuer")
    if claims.get("aud") != audience:
        raise AppleAuthError("Bad token audience")
    try:
        exp = int(claims.get("exp") or 0)
    except (TypeError, ValueError):
        exp = 0
    if exp <= int(time.time()):
        raise AppleAuthError("Token expired")
    if not claims.get("sub"):
        raise AppleAuthError("Token has no subject")
    return claims
