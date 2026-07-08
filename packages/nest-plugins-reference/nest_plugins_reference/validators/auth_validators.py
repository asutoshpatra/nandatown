# SPDX-License-Identifier: Apache-2.0
"""Adversarial validators for the ``asutosh_delegatable`` auth plugin.

Three attacks the default ``jwt`` auth plugin silently allows — because it has
no delegation surface at all (flat, bearer tokens with a per-token revocation
set):

1. **Scope escalation.** A holder mints a child token requesting scopes the
   parent never held. ``check_scope_escalation_blocked`` asserts the attempt is
   rejected — at ``delegate`` for honest callers, or at ``verify`` for a forged
   wider child.
2. **Stale parent.** A parent token is revoked, yet a child minted from it still
   verifies. ``check_cascading_revocation`` asserts a freshly delegated child
   verifies, and stops verifying once its parent is revoked.
3. **Audience confusion.** A token minted for agent *A* is presented by agent
   *B*. ``check_audience_confusion_blocked`` asserts the bound subject can
   present the token but a different agent cannot.

Each validator is plugin-agnostic: it drives only the public ``issue`` /
``delegate`` / ``verify`` / ``revoke`` surface via duck typing, so the *same*
check runs against both plugins. Against ``asutosh_delegatable`` every check
**passes**; against ``jwt`` every check **fails** — the checks cannot be
satisfied by a plugin with no delegation, which is the charter's bar for
"adversarial".

Example::

    from nest_plugins_reference.auth.delegatable_auth import DelegatableAuth
    report = await check_cascading_revocation(
        DelegatableAuth(clock=1000.0), AgentId("boss"), AgentId("worker")
    )
    assert report.passed, report.detail
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import cast

from nest_core.types import AgentId, AuthContext, Token

from nest_plugins_reference.validators.gossip_validators import ValidatorReport

_IssueFn = Callable[[AgentId, list[str]], Awaitable[Token]]
_DelegateFn = Callable[[Token, AgentId, list[str], int], Awaitable[Token]]
_VerifyFn = Callable[..., Awaitable[AuthContext]]
_RevokeFn = Callable[[Token], Awaitable[None]]


def _issue_fn(auth: object) -> _IssueFn:
    return cast("_IssueFn", getattr(auth, "issue"))  # noqa: B009


def _verify_fn(auth: object) -> _VerifyFn:
    return cast("_VerifyFn", getattr(auth, "verify"))  # noqa: B009


def _revoke_fn(auth: object) -> _RevokeFn:
    return cast("_RevokeFn", getattr(auth, "revoke"))  # noqa: B009


def _delegate_fn(auth: object) -> _DelegateFn | None:
    fn = getattr(auth, "delegate", None)
    if fn is None:
        return None
    return cast("_DelegateFn", fn)


async def check_scope_escalation_blocked(
    auth: object, subject: AgentId, audience: AgentId
) -> ValidatorReport:
    """Assert a child cannot obtain a scope its parent never held.

    Passes iff the delegation is rejected, or the verified child context does not
    contain the escalated scope. Against ``jwt`` (no ``delegate``) the attack is
    unpreventable, so the check fails.

    Example::

        report = await check_scope_escalation_blocked(auth, AgentId("a"), AgentId("b"))
        assert report.passed, report.detail
    """
    delegate = _delegate_fn(auth)
    if delegate is None:
        return ValidatorReport(
            passed=False, detail="plugin cannot delegate; scope cannot be attenuated"
        )
    parent = await _issue_fn(auth)(subject, ["read", "write"])
    try:
        child = await delegate(parent, audience, ["read", "write", "admin"], 60)
    except Exception as e:  # noqa: BLE001 - any rejection means the attack was blocked
        return ValidatorReport(
            passed=True, detail=f"escalation rejected at delegate: {type(e).__name__}"
        )
    try:
        ctx = await _verify_fn(auth)(child)
    except Exception as e:  # noqa: BLE001
        return ValidatorReport(
            passed=True, detail=f"escalation rejected at verify: {type(e).__name__}"
        )
    if "admin" in ctx.scopes:
        return ValidatorReport(passed=False, detail="child obtained a scope the parent never held")
    return ValidatorReport(passed=True, detail="escalated scope absent from verified context")


async def check_cascading_revocation(
    auth: object, subject: AgentId, audience: AgentId
) -> ValidatorReport:
    """Assert revoking a parent token invalidates a child delegated from it.

    Passes iff a freshly delegated child verifies, and fails to verify after its
    parent is revoked. Against ``jwt`` there is no delegation, so the check
    fails.

    Example::

        report = await check_cascading_revocation(auth, AgentId("a"), AgentId("b"))
        assert report.passed, report.detail
    """
    delegate = _delegate_fn(auth)
    if delegate is None:
        return ValidatorReport(
            passed=False, detail="plugin cannot delegate; revocation cannot cascade"
        )
    parent = await _issue_fn(auth)(subject, ["read"])
    child = await delegate(parent, audience, ["read"], 60)
    verify = _verify_fn(auth)
    try:
        await verify(child)
    except Exception as e:  # noqa: BLE001
        return ValidatorReport(
            passed=False, detail=f"freshly delegated child failed to verify: {e}"
        )
    await _revoke_fn(auth)(parent)
    try:
        await verify(child)
    except Exception as e:  # noqa: BLE001 - rejection after revocation is the pass condition
        return ValidatorReport(
            passed=True, detail=f"child rejected after parent revoked: {type(e).__name__}"
        )
    return ValidatorReport(
        passed=False, detail="child still valid after parent revoked (no cascade)"
    )


async def check_audience_confusion_blocked(
    auth: object, subject: AgentId, audience: AgentId, imposter: AgentId
) -> ValidatorReport:
    """Assert a token bound to one agent cannot be presented by another.

    Passes iff the bound subject can present the child and a different agent
    cannot. Against ``jwt`` there is no delegation or presenter binding, so the
    check fails.

    Example::

        report = await check_audience_confusion_blocked(
            auth, AgentId("a"), AgentId("b"), AgentId("evil")
        )
        assert report.passed, report.detail
    """
    delegate = _delegate_fn(auth)
    if delegate is None:
        return ValidatorReport(
            passed=False, detail="plugin cannot delegate; tokens are bearer-only"
        )
    parent = await _issue_fn(auth)(subject, ["read"])
    child = await delegate(parent, audience, ["read"], 60)
    verify = _verify_fn(auth)
    try:
        await verify(child, presenter=audience)
    except TypeError:
        return ValidatorReport(
            passed=False, detail="verify() does not bind a presenter; token is bearer-only"
        )
    except Exception as e:  # noqa: BLE001
        return ValidatorReport(passed=False, detail=f"legitimate audience rejected: {e}")
    try:
        await verify(child, presenter=imposter)
    except Exception as e:  # noqa: BLE001 - rejection of the imposter is the pass condition
        return ValidatorReport(passed=True, detail=f"imposter rejected: {type(e).__name__}")
    return ValidatorReport(passed=False, detail="imposter presented a token bound to another agent")
