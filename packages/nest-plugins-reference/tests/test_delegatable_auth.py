# SPDX-License-Identifier: Apache-2.0
"""Example-based + adversarial tests for the ``asutosh_delegatable`` auth plugin.

Three layers of coverage (mirrors the hybrid_x25519 plugin's test structure):

1. **Unit / round-trip** — issue/verify, offline delegation with narrowing,
   TTL and depth bounds, determinism, and the macaroon security property that a
   *forged wider child* (signed correctly by a holder) is rejected at verify.
2. **Adversarial discrimination** — the three validators
   (:mod:`nest_plugins_reference.validators.auth_validators`) MUST PASS against
   ``DelegatableAuth`` and MUST FAIL against the ``jwt`` reference plugin.
3. **Delegation-tree scenario** — a coordinator delegates to 3 intermediaries,
   each to leaf agents; revoking one intermediary cascades to exactly its
   subtree and no further.

Example::

    pytest packages/nest-plugins-reference/tests/test_delegatable_auth.py
"""

from __future__ import annotations

import json

from nest_core.types import AgentId, Token
from nest_plugins_reference.auth.delegatable_auth import (
    AudienceMismatchError,
    DelegatableAuth,
    DelegationError,
    RevokedAncestorError,
    ScopeEscalationError,
    TokenExpiredError,
)
from nest_plugins_reference.auth.jwt_auth import JwtAuth
from nest_plugins_reference.validators import (
    check_audience_confusion_blocked,
    check_cascading_revocation,
    check_scope_escalation_blocked,
)


def _auth(clock: float = 1000.0) -> DelegatableAuth:
    return DelegatableAuth(secret=b"test-secret", clock=clock)


# ---------------------------------------------------------------------------
# 1. Unit / round-trip
# ---------------------------------------------------------------------------


class TestIssueVerifyRoundTrip:
    async def test_root_token_verifies(self) -> None:
        auth = _auth()
        token = await auth.issue(AgentId("a1"), ["read", "write"])
        ctx = await auth.verify(token)
        assert ctx.subject == AgentId("a1")
        assert ctx.scopes == ["read", "write"]

    async def test_tampered_signature_rejected(self) -> None:
        auth = _auth()
        token = await auth.issue(AgentId("a1"), ["read"])
        obj = json.loads(str(token))
        obj["s"] = "0" * 64
        try:
            await auth.verify(Token(json.dumps(obj)))
        except Exception:  # noqa: BLE001 - any failure means "not accepted"
            return
        raise AssertionError("tampered token unexpectedly accepted")  # pragma: no cover

    async def test_expired_token_rejected(self) -> None:
        auth = DelegatableAuth(secret=b"s", clock=1000.0, default_ttl=10)
        token = await auth.issue(AgentId("a1"), ["read"])
        # A second authority sharing the secret but with an advanced clock: the
        # token is now past its expiry (deterministic, no wall-clock read).
        later = DelegatableAuth(secret=b"s", clock=2000.0, default_ttl=10)
        try:
            await later.verify(token)
        except TokenExpiredError:
            return
        raise AssertionError("expired token unexpectedly accepted")  # pragma: no cover


class TestDelegation:
    async def test_child_narrows_scope_and_subject(self) -> None:
        auth = _auth()
        root = await auth.issue(AgentId("boss"), ["read", "write", "deploy"])
        child = await auth.delegate(root, AgentId("worker"), ["read"], ttl=60)
        ctx = await auth.verify(child)
        assert ctx.subject == AgentId("worker")
        assert ctx.scopes == ["read"]

    async def test_delegate_broader_scope_raises(self) -> None:
        auth = _auth()
        root = await auth.issue(AgentId("boss"), ["read"])
        try:
            await auth.delegate(root, AgentId("worker"), ["read", "admin"], ttl=60)
        except ScopeEscalationError:
            return
        raise AssertionError("broader delegation unexpectedly allowed")  # pragma: no cover

    async def test_child_cannot_outlive_parent(self) -> None:
        auth = DelegatableAuth(secret=b"s", clock=1000.0, default_ttl=100)
        root = await auth.issue(AgentId("boss"), ["read"])
        try:
            await auth.delegate(root, AgentId("worker"), ["read"], ttl=10_000)
        except DelegationError:
            return
        raise AssertionError("over-long child unexpectedly allowed")  # pragma: no cover

    async def test_multi_hop_delegation_verifies(self) -> None:
        auth = _auth()
        root = await auth.issue(AgentId("boss"), ["read", "write", "deploy"])
        lead = await auth.delegate(root, AgentId("lead"), ["read", "write"], ttl=300)
        worker = await auth.delegate(lead, AgentId("worker"), ["read"], ttl=60)
        ctx = await auth.verify(worker)
        assert ctx.scopes == ["read"]

    async def test_revoking_parent_cascades_to_child(self) -> None:
        auth = _auth()
        root = await auth.issue(AgentId("boss"), ["read", "write"])
        child = await auth.delegate(root, AgentId("worker"), ["read"], ttl=60)
        assert (await auth.verify(child)).scopes == ["read"]
        await auth.revoke(root)
        try:
            await auth.verify(child)
        except RevokedAncestorError:
            return
        raise AssertionError("child survived parent revocation")  # pragma: no cover

    async def test_presenter_binding(self) -> None:
        auth = _auth()
        root = await auth.issue(AgentId("boss"), ["read"])
        child = await auth.delegate(root, AgentId("worker"), ["read"], ttl=60)
        assert (await auth.verify(child, presenter=AgentId("worker"))).scopes == ["read"]
        try:
            await auth.verify(child, presenter=AgentId("imposter"))
        except AudienceMismatchError:
            return
        raise AssertionError("imposter presented another agent's token")  # pragma: no cover

    async def test_forged_wider_child_rejected_at_verify(self) -> None:
        """The macaroon property: a holder knows the parent signature and can
        sign *any* child, so widening must be caught at verify, not just delegate."""
        auth = _auth()
        root = await auth.issue(AgentId("boss"), ["read"])
        parent_obj = json.loads(str(root))
        # Attacker forges a child granting itself "admin", signed with the known
        # parent signature (exactly what delegate() would use as the key).
        import hashlib
        import hmac

        forged_payload = {
            "sub": "attacker",
            "scopes": ["admin", "read"],
            "iat": 1000.0,
            "exp": 1000.0 + 60,
            "depth": 1,
            "tid": "forged0000000000",
        }
        canon = json.dumps(forged_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        forged_sig = hmac.new(bytes.fromhex(parent_obj["s"]), canon, hashlib.sha256).hexdigest()
        forged = Token(json.dumps({"p": forged_payload, "s": forged_sig, "parent": parent_obj}))
        try:
            await auth.verify(forged)
        except ScopeEscalationError:
            return
        raise AssertionError("forged wider child unexpectedly accepted")  # pragma: no cover

    async def test_determinism_same_clock_same_token(self) -> None:
        a1, a2 = _auth(), _auth()
        t1 = await a1.issue(AgentId("a1"), ["read", "write"])
        t2 = await a2.issue(AgentId("a1"), ["read", "write"])
        assert t1 == t2


# ---------------------------------------------------------------------------
# 2. Adversarial discrimination — validators pass vs delegatable, fail vs jwt
# ---------------------------------------------------------------------------


class TestValidatorsPassAgainstDelegatable:
    async def test_scope_escalation_blocked(self) -> None:
        report = await check_scope_escalation_blocked(_auth(), AgentId("boss"), AgentId("worker"))
        assert report.passed, report.detail

    async def test_cascading_revocation(self) -> None:
        report = await check_cascading_revocation(_auth(), AgentId("boss"), AgentId("worker"))
        assert report.passed, report.detail

    async def test_audience_confusion_blocked(self) -> None:
        report = await check_audience_confusion_blocked(
            _auth(), AgentId("boss"), AgentId("worker"), AgentId("imposter")
        )
        assert report.passed, report.detail


class TestValidatorsFailAgainstJwt:
    """The same validators must be unsatisfiable by the flat ``jwt`` reference."""

    async def test_scope_escalation_not_prevented(self) -> None:
        report = await check_scope_escalation_blocked(
            JwtAuth(secret=b"s"), AgentId("boss"), AgentId("worker")
        )
        assert not report.passed

    async def test_no_cascading_revocation(self) -> None:
        report = await check_cascading_revocation(
            JwtAuth(secret=b"s"), AgentId("boss"), AgentId("worker")
        )
        assert not report.passed

    async def test_no_audience_binding(self) -> None:
        report = await check_audience_confusion_blocked(
            JwtAuth(secret=b"s"), AgentId("boss"), AgentId("worker"), AgentId("imposter")
        )
        assert not report.passed


# ---------------------------------------------------------------------------
# 3. Delegation-tree scenario (runnable form of the YAML)
# ---------------------------------------------------------------------------


class TestDelegationTree:
    async def test_revoking_one_intermediary_cascades_to_its_subtree_only(self) -> None:
        auth = _auth()
        root = await auth.issue(AgentId("coordinator"), ["read", "write", "deploy"])
        leads = {
            name: await auth.delegate(root, AgentId(name), ["read", "write"], ttl=300)
            for name in ("lead-0", "lead-1", "lead-2")
        }
        workers: dict[str, Token] = {}
        for lead_name, lead_token in leads.items():
            for i in range(4):
                wname = f"{lead_name}-worker-{i}"
                workers[wname] = await auth.delegate(lead_token, AgentId(wname), ["read"], ttl=60)

        # All 12 workers verify initially.
        for token in workers.values():
            assert (await auth.verify(token)).scopes == ["read"]

        # Revoke one intermediary; only its 4 workers should now fail.
        await auth.revoke(leads["lead-1"])
        for wname, token in workers.items():
            if wname.startswith("lead-1"):
                try:
                    await auth.verify(token)
                except RevokedAncestorError:
                    pass
                else:  # pragma: no cover
                    raise AssertionError(f"{wname} survived its lead's revocation")
            else:
                assert (await auth.verify(token)).scopes == ["read"]
