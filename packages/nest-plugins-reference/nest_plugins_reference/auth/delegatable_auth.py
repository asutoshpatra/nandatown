# SPDX-License-Identifier: Apache-2.0
"""Delegatable capability tokens with cascading revocation (macaroon-style).

The reference ``jwt`` auth plugin can only ``issue``, ``verify``, and ``revoke``
flat tokens: an agent cannot hand a *narrower* capability to another agent
without going back to the issuer, and revoking a parent token has no effect on
any tokens minted from it. Multi-agent workflows need both — an orchestrator
must be able to hand a leaf agent a tightly-scoped, short-lived sub-token
offline, and pulling the orchestrator's token must invalidate the whole subtree.

This plugin adds a fourth operation, :meth:`DelegatableAuth.delegate`, built on
the *macaroon* caveat-chaining idea (Birgisson et al., 2014):

* A token carries a signed claim set ``{tid, sub, scopes, iat, exp, depth}`` and
  embeds its parent token, forming a chain from a root down to the leaf.
* The root is signed with the authority's secret. Each child is signed with its
  **parent's signature as the key** — so any holder of a token can attenuate it
  into a child *offline*, with no secret and no issuer round-trip.
* Because a holder can therefore sign *any* child (it knows the parent
  signature), attenuation is only meaningful if the verifier **enforces
  narrowing**: :meth:`verify` re-checks, at every hop, that child scopes are a
  subset of the parent's and that a child never outlives its parent. A forged
  "child" that widens scope is signed correctly yet rejected at verify time.
* Revocation is by token id (``tid``). :meth:`verify` walks the whole chain and
  rejects the leaf if *any* ancestor id is revoked — so one ``revoke`` of a
  parent cascades to every descendant with no per-child bookkeeping.

Everything is deterministic: no wall-clock reads unless the caller omits a
``clock``, and token ids come from a per-instance counter folded into a content
hash, so a fixed call order yields byte-identical tokens.

Example::

    auth = DelegatableAuth(secret=b"s", clock=1000.0)
    root = await auth.issue(AgentId("orchestrator"), ["read", "write", "deploy"])
    child = await auth.delegate(root, AgentId("worker"), ["read"], ttl=60)
    ctx = await auth.verify(child, presenter=AgentId("worker"))
    assert ctx.scopes == ["read"]
    await auth.revoke(root)          # cascades
    # verifying child now raises RevokedAncestorError
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from typing import Any, cast

from nest_core.types import AgentId, AuthContext, Token


class AuthError(ValueError):
    """Base class for all delegatable-auth failures.

    Example::

        try:
            await auth.verify(bad_token)
        except AuthError as e:
            print(e)
    """


class InvalidTokenError(AuthError):
    """Raised when a token is malformed or its signature chain does not check out.

    Example::

        raise InvalidTokenError("signature chain broken")
    """


class TokenExpiredError(AuthError):
    """Raised when the leaf token's expiry is in the past.

    Example::

        raise TokenExpiredError("token expired")
    """


class RevokedAncestorError(AuthError):
    """Raised when the token or any of its ancestors has been revoked.

    Example::

        raise RevokedAncestorError("token abc123 (or an ancestor) is revoked")
    """


class ScopeEscalationError(AuthError):
    """Raised when a child requests scopes the parent does not hold.

    Enforced both at :meth:`DelegatableAuth.delegate` (honest callers fail fast)
    and at :meth:`DelegatableAuth.verify` (a forged wider child is rejected).

    Example::

        raise ScopeEscalationError("requested scopes ['admin'] exceed parent ['read']")
    """


class AudienceMismatchError(AuthError):
    """Raised when a token is presented by an agent other than its subject.

    Example::

        raise AudienceMismatchError("token bound to worker, presented by imposter")
    """


class DelegationError(AuthError):
    """Raised on an invalid delegation request (bad TTL, depth, or lifetime).

    Example::

        raise DelegationError("child ttl would outlive parent")
    """


@dataclass(frozen=True)
class _Claims:
    """Typed view of a single token's signed claim set."""

    tid: str
    sub: str
    scopes: tuple[str, ...]
    iat: float
    exp: float
    depth: int


@dataclass(frozen=True)
class _TokenNode:
    """One link in a token chain: the raw claim payload plus its signature."""

    payload: dict[str, Any]
    sig: str


def _canon(payload: dict[str, Any]) -> bytes:
    """Canonical, sort-keyed JSON encoding used for signing and hashing.

    Example::

        digest = _canon({"b": 1, "a": 2})  # -> b'{"a":2,"b":1}'
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _extract_claims(payload: dict[str, Any]) -> _Claims:
    """Validate an untrusted payload dict and project it to typed :class:`_Claims`.

    Raises:
        InvalidTokenError: If a claim is missing or has the wrong type.

    Example::

        claims = _extract_claims({"tid": "x", "sub": "a", "scopes": [],
                                  "iat": 0.0, "exp": 1.0, "depth": 0})
    """
    missing = {"tid", "sub", "scopes", "iat", "exp", "depth"} - payload.keys()
    if missing:
        msg = f"token missing claims: {sorted(missing)}"
        raise InvalidTokenError(msg)
    tid = payload["tid"]
    sub = payload["sub"]
    scopes_raw = payload["scopes"]
    iat = payload["iat"]
    exp = payload["exp"]
    depth = payload["depth"]
    if not isinstance(tid, str) or not isinstance(sub, str):
        msg = "tid and sub must be strings"
        raise InvalidTokenError(msg)
    if isinstance(depth, bool) or not isinstance(depth, int):
        msg = "depth must be an int"
        raise InvalidTokenError(msg)
    if isinstance(iat, bool) or not isinstance(iat, (int, float)):
        msg = "iat must be a number"
        raise InvalidTokenError(msg)
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        msg = "exp must be a number"
        raise InvalidTokenError(msg)
    if not isinstance(scopes_raw, list):
        msg = "scopes must be a list of strings"
        raise InvalidTokenError(msg)
    scopes_list = cast("list[object]", scopes_raw)
    if not all(isinstance(s, str) for s in scopes_list):
        msg = "scopes must be a list of strings"
        raise InvalidTokenError(msg)
    scopes = cast("list[str]", scopes_list)
    return _Claims(
        tid=tid, sub=sub, scopes=tuple(scopes), iat=float(iat), exp=float(exp), depth=depth
    )


class DelegatableAuth:
    """Macaroon-style auth with offline delegation and cascading revocation.

    Satisfies the :class:`~nest_core.layers.auth.Auth` protocol (``issue`` /
    ``verify`` / ``revoke``) and adds :meth:`delegate`. ``verify`` accepts an
    optional keyword-only ``presenter`` to bind a token to the agent allowed to
    present it; omitting it preserves the bare ``Auth`` contract.

    Example::

        auth = DelegatableAuth(secret=b"s", clock=1000.0)
        root = await auth.issue(AgentId("boss"), ["read", "write"])
        child = await auth.delegate(root, AgentId("worker"), ["read"], ttl=30)
        assert (await auth.verify(child)).scopes == ["read"]
    """

    def __init__(
        self,
        secret: bytes = b"nest-delegatable-secret",
        clock: float | None = None,
        max_depth: int = 16,
        default_ttl: int = 3600,
    ) -> None:
        self._secret = secret
        self._clock = clock
        self._max_depth = max_depth
        self._default_ttl = default_ttl
        self._revoked: set[str] = set()
        self._counter = 0

    # -- helpers ---------------------------------------------------------

    def _now(self) -> float:
        if self._clock is not None:
            return self._clock
        return time.time()

    @staticmethod
    def _sign(key: bytes, payload: dict[str, Any]) -> str:
        return hmac.new(key, _canon(payload), hashlib.sha256).hexdigest()

    def _next_tid(self, core: dict[str, Any]) -> str:
        self._counter += 1
        raw = f"{self._counter}:{_canon(core).decode('utf-8')}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _encode(obj: dict[str, Any]) -> Token:
        return Token(json.dumps(obj, sort_keys=True, separators=(",", ":")))

    def _parse_chain(self, token: Token) -> list[_TokenNode]:
        """Decode a nested token into an ordered root-to-leaf list of nodes.

        Raises:
            InvalidTokenError: If the token is malformed or too deep.
        """
        try:
            top: Any = json.loads(str(token))
        except (ValueError, TypeError) as e:
            msg = "malformed token"
            raise InvalidTokenError(msg) from e
        nodes: list[_TokenNode] = []
        cur: Any = top
        seen = 0
        while cur is not None:
            if not isinstance(cur, dict):
                msg = "malformed token node"
                raise InvalidTokenError(msg)
            node = cast("dict[str, Any]", cur)
            payload = node.get("p")
            sig = node.get("s")
            if not isinstance(payload, dict) or not isinstance(sig, str):
                msg = "token node missing 'p'/'s' fields"
                raise InvalidTokenError(msg)
            nodes.append(_TokenNode(payload=cast("dict[str, Any]", payload), sig=sig))
            cur = node.get("parent")
            seen += 1
            if seen > self._max_depth + 1:
                msg = "token chain exceeds max depth"
                raise InvalidTokenError(msg)
        nodes.reverse()
        return nodes

    # -- Auth protocol ---------------------------------------------------

    async def issue(self, subject: AgentId, scopes: list[str]) -> Token:
        """Issue a fresh root token for ``subject`` with ``scopes``.

        Example::

            token = await auth.issue(AgentId("a1"), ["read", "write"])
        """
        now = self._now()
        core = {
            "sub": str(subject),
            "scopes": sorted(set(scopes)),
            "iat": now,
            "exp": now + self._default_ttl,
            "depth": 0,
        }
        payload = {**core, "tid": self._next_tid(core)}
        sig = self._sign(self._secret, payload)
        return self._encode({"p": payload, "s": sig, "parent": None})

    async def delegate(
        self, parent_token: Token, audience: AgentId, scopes_subset: list[str], ttl: int
    ) -> Token:
        """Mint a narrower, shorter-lived child token for ``audience``, offline.

        The child's scopes must be a subset of the parent's and its lifetime must
        not exceed the parent's expiry. No secret is required — only the parent
        token — so any holder can attenuate.

        Example::

            child = await auth.delegate(root, AgentId("worker"), ["read"], ttl=60)

        Raises:
            ScopeEscalationError: If ``scopes_subset`` is not within the parent's.
            DelegationError: If ``ttl`` is non-positive, the depth limit is
                exceeded, or the child would outlive the parent.
        """
        parent = _extract_claims(self._parse_chain(parent_token)[-1].payload)
        requested = set(scopes_subset)
        if not requested <= set(parent.scopes):
            extra = sorted(requested - set(parent.scopes))
            msg = f"requested scopes {extra} exceed parent scopes {sorted(parent.scopes)}"
            raise ScopeEscalationError(msg)
        if ttl <= 0:
            msg = f"ttl must be positive: {ttl}"
            raise DelegationError(msg)
        if parent.depth + 1 > self._max_depth:
            msg = f"delegation depth {parent.depth + 1} exceeds max {self._max_depth}"
            raise DelegationError(msg)
        now = self._now()
        exp = now + ttl
        if exp > parent.exp:
            msg = "child ttl would outlive parent"
            raise DelegationError(msg)
        core = {
            "sub": str(audience),
            "scopes": sorted(requested),
            "iat": now,
            "exp": exp,
            "depth": parent.depth + 1,
        }
        payload = {**core, "tid": self._next_tid(core)}
        parent_obj: Any = json.loads(str(parent_token))
        sig = self._sign(bytes.fromhex(self._parse_chain(parent_token)[-1].sig), payload)
        return self._encode({"p": payload, "s": sig, "parent": parent_obj})

    async def verify(self, token: Token, *, presenter: AgentId | None = None) -> AuthContext:
        """Verify a token's chain and return the leaf :class:`AuthContext`.

        Checks, in order: the HMAC signature chain from the root down; that each
        hop narrows scope and never outlives its parent; that no ancestor id is
        revoked (cascading); that the leaf has not expired; and, if ``presenter``
        is given, that it matches the token's subject.

        Example::

            ctx = await auth.verify(child, presenter=AgentId("worker"))

        Raises:
            InvalidTokenError, ScopeEscalationError, RevokedAncestorError,
            TokenExpiredError, AudienceMismatchError: On the respective failure.
        """
        chain = self._parse_chain(token)
        key = self._secret
        for node in chain:
            expected = self._sign(key, node.payload)
            if not hmac.compare_digest(expected, node.sig):
                msg = "signature chain broken"
                raise InvalidTokenError(msg)
            key = bytes.fromhex(node.sig)

        claims = [_extract_claims(node.payload) for node in chain]
        for parent, child in zip(claims, claims[1:], strict=False):
            if not set(child.scopes) <= set(parent.scopes):
                msg = "child scopes exceed parent scopes"
                raise ScopeEscalationError(msg)
            if child.exp > parent.exp:
                msg = "child token outlives its parent"
                raise InvalidTokenError(msg)
            if child.depth != parent.depth + 1:
                msg = "non-monotonic delegation depth"
                raise InvalidTokenError(msg)

        for claim in claims:
            if claim.tid in self._revoked:
                msg = f"token {claim.tid} (or an ancestor) is revoked"
                raise RevokedAncestorError(msg)

        leaf = claims[-1]
        if leaf.exp < self._now():
            msg = "token expired"
            raise TokenExpiredError(msg)
        if presenter is not None and leaf.sub != str(presenter):
            msg = f"token bound to {leaf.sub}, presented by {presenter}"
            raise AudienceMismatchError(msg)
        return AuthContext(
            subject=AgentId(leaf.sub),
            scopes=list(leaf.scopes),
            issued_at=leaf.iat,
            expires_at=leaf.exp,
        )

    async def revoke(self, token: Token) -> None:
        """Revoke a token by id; revoking a parent cascades to all descendants.

        Example::

            await auth.revoke(root)
        """
        leaf = _extract_claims(self._parse_chain(token)[-1].payload)
        self._revoked.add(leaf.tid)
