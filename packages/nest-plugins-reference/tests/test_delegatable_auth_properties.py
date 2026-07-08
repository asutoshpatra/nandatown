# SPDX-License-Identifier: Apache-2.0
"""Hypothesis property-based tests for the ``asutosh_delegatable`` auth plugin.

Each invariant is checked over generated scope sets, subsets, chain depths, and
agent names — so the guarantees hold for *all* inputs, not just the hand-picked
cases in ``test_delegatable_auth.py``:

1. **Narrowing completeness.** Delegating *any* subset of a parent's scopes
   succeeds and verifies to exactly that subset.
2. **Escalation soundness.** Delegating *any* scope set containing something the
   parent lacks is always rejected.
3. **Cascading revocation.** In a chain of *any* depth, revoking *any* ancestor
   makes the leaf fail verification.
4. **Presenter binding.** A delegated token verifies for its bound subject and
   never for a different presenter.

The plugin's ``issue``/``delegate``/``verify``/``revoke`` are ``async`` by the
``Auth`` protocol, so each property drives them through ``asyncio.run`` inside an
otherwise-synchronous Hypothesis test.

Example::

    pytest packages/nest-plugins-reference/tests/test_delegatable_auth_properties.py
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st
from nest_core.types import AgentId
from nest_plugins_reference.auth.delegatable_auth import (
    AudienceMismatchError,
    DelegatableAuth,
    RevokedAncestorError,
    ScopeEscalationError,
)

# Lowercase g-z only: distinctive scope/agent names that never collide with the
# uppercase sentinels used below for "definitely-absent" values.
_names = st.text(alphabet="ghijklmnopqrstuvwxyz", min_size=1, max_size=6)
_scope_sets = st.sets(_names, min_size=1, max_size=6)


def _auth() -> DelegatableAuth:
    return DelegatableAuth(secret=b"prop-secret", clock=1000.0)


def _run(coro: Coroutine[Any, Any, None]) -> None:
    asyncio.run(coro)


@settings(max_examples=50, deadline=None)
@given(parent_scopes=_scope_sets, data=st.data())
def test_any_subset_delegates_and_verifies(parent_scopes: set[str], data: st.DataObject) -> None:
    subset: set[str] = data.draw(st.sets(st.sampled_from(sorted(parent_scopes))))

    async def scenario() -> None:
        auth = _auth()
        root = await auth.issue(AgentId("boss"), sorted(parent_scopes))
        child = await auth.delegate(root, AgentId("worker"), sorted(subset), ttl=60)
        ctx = await auth.verify(child)
        assert ctx.scopes == sorted(subset)

    _run(scenario())


@settings(max_examples=50, deadline=None)
@given(parent_scopes=_scope_sets, data=st.data())
def test_any_superset_is_rejected(parent_scopes: set[str], data: st.DataObject) -> None:
    subset: set[str] = data.draw(st.sets(st.sampled_from(sorted(parent_scopes))))
    # "ROOT" is uppercase, so it can never be one of the g-z parent scopes.
    requested = sorted(subset | {"ROOT"})

    async def scenario() -> None:
        auth = _auth()
        root = await auth.issue(AgentId("boss"), sorted(parent_scopes))
        try:
            await auth.delegate(root, AgentId("worker"), requested, ttl=60)
        except ScopeEscalationError:
            return
        raise AssertionError("escalation was not rejected")

    _run(scenario())


@settings(max_examples=40, deadline=None)
@given(depth=st.integers(min_value=1, max_value=6), data=st.data())
def test_revoking_any_ancestor_cascades(depth: int, data: st.DataObject) -> None:
    ancestor_idx: int = data.draw(st.integers(min_value=0, max_value=depth - 1))

    async def scenario() -> None:
        auth = _auth()
        chain = [await auth.issue(AgentId("a0"), ["read", "write", "deploy"])]
        for i in range(1, depth + 1):
            chain.append(await auth.delegate(chain[-1], AgentId(f"a{i}"), ["read"], ttl=100))
        leaf = chain[-1]
        assert (await auth.verify(leaf)).scopes == ["read"]
        await auth.revoke(chain[ancestor_idx])
        try:
            await auth.verify(leaf)
        except RevokedAncestorError:
            return
        raise AssertionError("leaf survived revocation of an ancestor")

    _run(scenario())


@settings(max_examples=50, deadline=None)
@given(subject=_names, audience=_names)
def test_presenter_binding_holds(subject: str, audience: str) -> None:
    async def scenario() -> None:
        auth = _auth()
        root = await auth.issue(AgentId(subject), ["read"])
        child = await auth.delegate(root, AgentId(audience), ["read"], ttl=60)
        assert (await auth.verify(child, presenter=AgentId(audience))).scopes == ["read"]
        try:
            # "IMPOSTER" is uppercase, so it never equals the g-z audience name.
            await auth.verify(child, presenter=AgentId("IMPOSTER"))
        except AudienceMismatchError:
            return
        raise AssertionError("a non-subject presenter was accepted")

    _run(scenario())
