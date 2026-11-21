"""Fake policy DB lookup, keyed by policy_number.

Note: `lob_mismatch` is not computed here. It compares the agent's own
stage-1 guess of line_of_business against the looked-up policy -- that
guess doesn't exist until the agent runs, so it's not a lookup-time concept.
"""

from __future__ import annotations

from src.schema import LookupStatus, Policy


class PolicyIndex:
    def __init__(self, policies: list[Policy]):
        self._by_number = {p.policy_number: p for p in policies}

    def get(self, policy_number: str | None) -> Policy | None:
        if policy_number is None:
            return None
        return self._by_number.get(policy_number)

    def lookup_status(self, policy_number: str | None) -> LookupStatus:
        return LookupStatus.found if self.get(policy_number) is not None else LookupStatus.not_found
