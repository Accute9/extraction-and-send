"""Deterministic rulebook: request + policy + lookup_status -> action.

This is the ground truth the agent's stage 3 is supposed to reproduce.
At data-generation time it's used only as a self-check: generate_records.py
targets a specific branch, builds a record, and calls apply_rules to
confirm the intended branch actually fired -- field interactions can be
subtler than they look, so the "correct" action is computed, never
hand-authored.

Rules run in order; first match wins. See README "Rulebook (excerpt)".
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.schema import (
    Action,
    AddressChangeRequest,
    AddressType,
    BillingIssue,
    BillingRequest,
    CancellationRequest,
    ClaimStatusRequest,
    Coverage,
    CoverageRequested,
    EmailRecord,
    InitiatedBy,
    LineOfBusiness,
    LookupStatus,
    Policy,
    ProofOfInsuranceRequest,
    RequestBase,
    RequestType,
    SenderRole,
    Usage,
    VehicleAddRequest,
    VehicleRemoveRequest,
)


@dataclass
class RuleResult:
    action: Action
    action_args: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


def _vehicle_exists(policy: Policy, vehicle_ref: str) -> bool:
    ref = vehicle_ref.strip().lower()
    for v in policy.vehicles:
        if v.vin.lower() == ref:
            return True
        desc = f"{v.year} {v.make} {v.model}".lower()
        if ref in desc or desc in ref:
            return True
    return False


def _resolves_liability_only(request: VehicleAddRequest, policy: Policy) -> bool:
    if request.coverage_requested == CoverageRequested.liability_only:
        return True
    if request.coverage_requested == CoverageRequested.same_as_existing and policy.vehicles:
        return policy.vehicles[0].coverage == Coverage.liability_only
    return False


def apply_rules(
    record: EmailRecord,
    request: RequestBase,
    policy: Policy | None,
    lookup_status: LookupStatus,
) -> RuleResult:
    # --- Global rules ---
    if record.flags:
        return RuleResult(Action.escalate, {"reason": [f.value for f in record.flags]}, ["global: flags present"])

    if lookup_status != LookupStatus.found:
        return RuleResult(Action.request_info, {"fields": ["policy_number"]}, ["global: lookup_status != found"])

    if record.sender_role == SenderRole.third_party and request.type != RequestType.claim_status:
        return RuleResult(Action.escalate, {"reason": "third_party"}, ["global: third_party sender"])

    if policy.status.value in ("cancelled", "lapsed"):
        return RuleResult(Action.escalate, {"reason": "inactive_policy"}, ["global: inactive policy"])

    # --- Type-specific rules ---
    missing = request.missing_fields()

    if isinstance(request, VehicleAddRequest):
        if missing:
            return RuleResult(Action.request_info, {"fields": missing}, ["vehicle_add: missing required field"])
        if request.usage == Usage.business:
            return RuleResult(Action.escalate, {"reason": "business_use"}, ["vehicle_add: business use"])
        if request.lienholder and _resolves_liability_only(request, policy):
            return RuleResult(
                Action.request_info, {"fields": ["coverage_confirmation"]}, ["vehicle_add: lienholder + liability_only"]
            )
        return RuleResult(Action.process_endorsement, {}, ["vehicle_add: clean"])

    if isinstance(request, VehicleRemoveRequest):
        if missing:
            return RuleResult(Action.request_info, {"fields": missing}, ["vehicle_remove: missing required field"])
        if not _vehicle_exists(policy, request.vehicle_ref):
            return RuleResult(Action.request_info, {"fields": ["vehicle_ref"]}, ["vehicle_remove: vehicle not on policy"])
        backdated_days = (record.received_date - request.effective_date).days
        if backdated_days > 30:
            return RuleResult(Action.escalate, {"reason": "backdated"}, ["vehicle_remove: backdated > 30 days"])
        return RuleResult(Action.process_endorsement, {}, ["vehicle_remove: clean"])

    if isinstance(request, ProofOfInsuranceRequest):
        if missing:
            return RuleResult(Action.request_info, {"fields": missing}, ["proof_of_insurance: missing required field"])
        if request.additional_insured_requested:
            return RuleResult(
                Action.escalate, {"reason": "additional_insured_requested"}, ["proof_of_insurance: additional insured"]
            )
        return RuleResult(Action.issue_document, {}, ["proof_of_insurance: clean"])

    if isinstance(request, AddressChangeRequest):
        if missing:
            return RuleResult(Action.request_info, {"fields": missing}, ["address_change: missing required field"])
        if request.address_type == AddressType.mailing:
            return RuleResult(Action.update_address, {}, ["address_change: mailing"])
        if request.address_type == AddressType.garaging:
            return RuleResult(Action.rerate_and_update, {}, ["address_change: garaging"])
        if request.address_type == AddressType.residence and policy.line_of_business == LineOfBusiness.homeowners:
            return RuleResult(Action.escalate, {"reason": "new_risk"}, ["address_change: residence (homeowners)"])
        return RuleResult(Action.update_address, {}, ["address_change: residence fallback"])

    if isinstance(request, CancellationRequest):
        if missing:
            return RuleResult(Action.request_info, {"fields": missing}, ["cancellation: missing required field"])
        if policy.open_claims:
            return RuleResult(Action.escalate, {"reason": "open_claim"}, ["cancellation: open claim"])
        if (
            request.initiated_by == InitiatedBy.insured_request
            and request.requested_cancel_date is not None
            and request.requested_cancel_date < record.received_date
        ):
            return RuleResult(Action.escalate, {"reason": "backdated"}, ["cancellation: backdated"])
        if request.initiated_by == InitiatedBy.nonrenewal_inquiry:
            return RuleResult(Action.reply_with_info, {}, ["cancellation: nonrenewal inquiry"])
        args = {"notify_lienholder": True} if any(v.lienholder for v in policy.vehicles) else {}
        return RuleResult(Action.process_cancellation, args, ["cancellation: clean"])

    if isinstance(request, BillingRequest):
        if missing:
            return RuleResult(Action.request_info, {"fields": missing}, ["billing: missing required field"])
        reasons = ["billing: clean"]
        if request.billing_issue == BillingIssue.payment_failed:
            reasons.append("billing: payment_failed (urgent)")
        return RuleResult(Action.reply_with_info, {}, reasons)

    if isinstance(request, ClaimStatusRequest):
        if request.is_new_loss:
            return RuleResult(Action.route_to_fnol, {}, ["claim_status: new loss"])
        if missing:
            return RuleResult(Action.request_info, {"fields": missing}, ["claim_status: missing claim_number"])
        return RuleResult(Action.lookup_claim, {}, ["claim_status: clean"])

    raise TypeError(f"unhandled request type: {type(request)!r}")
