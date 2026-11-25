"""Rulebook unit tests. No LLM, no network -- apply_rules is a pure function
of (record, request, policy, lookup_status), so every branch in the README
rulebook excerpt gets a small, direct, constructed fixture here rather than
being reachable only indirectly through generated data or a live pipeline run.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.rules import apply_rules
from src.schema import (
    Action,
    Address,
    AddressChangeRequest,
    AddressType,
    BillingInfo,
    BillingIssue,
    BillingRequest,
    CancellationReason,
    CancellationRequest,
    Claim,
    ClaimRecordStatus,
    ClaimStatusRequest,
    Coverage,
    CoverageRequested,
    EmailRecord,
    Flag,
    InitiatedBy,
    LineOfBusiness,
    LookupStatus,
    LossType,
    Policy,
    PolicyStatus,
    ProofOfInsuranceRequest,
    RequestType,
    SenderRole,
    Source,
    Usage,
    Vehicle,
    VehicleAddRequest,
    VehicleRemoveRequest,
)

REF = date(2026, 11, 1)


def make_record(**overrides) -> EmailRecord:
    defaults = dict(
        email_id="T1",
        received_date=REF,
        sender_email="x@example.com",
        sender_role=SenderRole.insured,
        policy_number="PA-0000001",
        flags=[],
        requests=[],
        source=Source.generated,
    )
    defaults.update(overrides)
    return EmailRecord(**defaults)


def make_policy(**overrides) -> Policy:
    defaults = dict(
        policy_number="PA-0000001",
        line_of_business=LineOfBusiness.personal_auto,
        status=PolicyStatus.active,
        named_insured="Jamie Test",
        term_start=date(2026, 1, 1),
        term_end=date(2027, 1, 1),
        mailing_address=Address(street="1 Main St", city="Springfield", state="IL", zip="62701"),
        vehicles=[],
        drivers=[],
        billing=BillingInfo(payment_plan="monthly", autopay=False, next_due_date=REF, premium_amount=100.0, past_due=False),
        open_claims=[],
    )
    defaults.update(overrides)
    return Policy(**defaults)


# --- Global rules ---------------------------------------------------------


def test_global_flags_present_escalates_regardless_of_type():
    record = make_record(flags=[Flag.injury])
    policy = make_policy()
    req = BillingRequest(request_id="r1", billing_issue=BillingIssue.payment_failed)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.escalate
    assert "global: flags present" in result.reasons


def test_global_lookup_not_found_requests_info():
    record = make_record()
    req = BillingRequest(request_id="r1", billing_issue=BillingIssue.payment_failed)
    result = apply_rules(record, req, None, LookupStatus.not_found)
    assert result.action == Action.request_info
    assert result.action_args == {"fields": ["policy_number"]}


def test_global_third_party_escalates_for_non_claim_status():
    record = make_record(sender_role=SenderRole.third_party)
    policy = make_policy()
    req = BillingRequest(request_id="r1", billing_issue=BillingIssue.payment_failed)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.escalate
    assert result.action_args["reason"] == "third_party"


def test_global_third_party_does_not_escalate_claim_status():
    record = make_record(sender_role=SenderRole.third_party)
    policy = make_policy()
    req = ClaimStatusRequest(request_id="r1", is_new_loss=True, loss_type=LossType.collision)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.route_to_fnol


@pytest.mark.parametrize("status", [PolicyStatus.cancelled, PolicyStatus.lapsed])
def test_global_inactive_policy_escalates(status):
    record = make_record()
    policy = make_policy(status=status)
    req = BillingRequest(request_id="r1", billing_issue=BillingIssue.payment_failed)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.escalate
    assert result.action_args["reason"] == "inactive_policy"


def test_pending_cancellation_is_not_inactive():
    record = make_record()
    policy = make_policy(status=PolicyStatus.pending_cancellation)
    req = BillingRequest(request_id="r1", billing_issue=BillingIssue.payment_failed)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action != Action.escalate


# --- vehicle_add ------------------------------------------------------------


def test_vehicle_add_missing_field_requests_info():
    record = make_record()
    policy = make_policy()
    req = VehicleAddRequest(request_id="r1", year=2020, make="Honda", model="Civic", vin=None, effective_date=REF)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.request_info
    assert "vin" in result.action_args["fields"]


def test_vehicle_add_business_use_escalates():
    record = make_record()
    policy = make_policy()
    req = VehicleAddRequest(
        request_id="r1", year=2020, make="Honda", model="Civic", vin="1" * 17, effective_date=REF, usage=Usage.business
    )
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.escalate
    assert result.action_args["reason"] == "business_use"


def test_vehicle_add_lienholder_with_liability_only_requests_confirmation():
    record = make_record()
    policy = make_policy()
    req = VehicleAddRequest(
        request_id="r1",
        year=2020,
        make="Honda",
        model="Civic",
        vin="1" * 17,
        effective_date=REF,
        lienholder="Acme Finance",
        coverage_requested=CoverageRequested.liability_only,
    )
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.request_info
    assert result.action_args["fields"] == ["coverage_confirmation"]


def test_vehicle_add_clean_processes_endorsement():
    record = make_record()
    policy = make_policy()
    req = VehicleAddRequest(request_id="r1", year=2020, make="Honda", model="Civic", vin="1" * 17, effective_date=REF)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.process_endorsement


# --- vehicle_remove ----------------------------------------------------------


def test_vehicle_remove_not_on_policy_requests_info():
    record = make_record()
    policy = make_policy(vehicles=[Vehicle(vehicle_id="v1", year=2019, make="Toyota", model="Camry", vin="2" * 17, coverage=Coverage.full)])
    req = VehicleRemoveRequest(request_id="r1", vehicle_ref="some other car", effective_date=REF)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.request_info
    assert result.action_args["fields"] == ["vehicle_ref"]


def test_vehicle_remove_backdated_over_30_days_escalates():
    record = make_record(received_date=REF)
    vin = "3" * 17
    policy = make_policy(vehicles=[Vehicle(vehicle_id="v1", year=2019, make="Toyota", model="Camry", vin=vin, coverage=Coverage.full)])
    req = VehicleRemoveRequest(request_id="r1", vehicle_ref=vin, effective_date=REF - timedelta(days=45))
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.escalate
    assert result.action_args["reason"] == "backdated"


def test_vehicle_remove_recently_backdated_is_clean():
    record = make_record(received_date=REF)
    vin = "4" * 17
    policy = make_policy(vehicles=[Vehicle(vehicle_id="v1", year=2019, make="Toyota", model="Camry", vin=vin, coverage=Coverage.full)])
    req = VehicleRemoveRequest(request_id="r1", vehicle_ref=vin, effective_date=REF - timedelta(days=5))
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.process_endorsement


# --- proof_of_insurance -------------------------------------------------------


def test_proof_of_insurance_additional_insured_escalates():
    record = make_record()
    policy = make_policy()
    req = ProofOfInsuranceRequest(
        request_id="r1",
        document_type="id_card",
        recipient_name="Jamie",
        recipient_contact="jamie@example.com",
        additional_insured_requested=True,
    )
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.escalate


def test_proof_of_insurance_clean_issues_document():
    record = make_record()
    policy = make_policy()
    req = ProofOfInsuranceRequest(
        request_id="r1", document_type="id_card", recipient_name="Jamie", recipient_contact="jamie@example.com"
    )
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.issue_document


# --- address_change -----------------------------------------------------------


@pytest.mark.parametrize(
    "address_type,lob,expected",
    [
        (AddressType.mailing, LineOfBusiness.personal_auto, Action.update_address),
        (AddressType.garaging, LineOfBusiness.personal_auto, Action.rerate_and_update),
        (AddressType.residence, LineOfBusiness.homeowners, Action.escalate),
    ],
)
def test_address_change_branches(address_type, lob, expected):
    record = make_record()
    policy = make_policy(line_of_business=lob)
    req = AddressChangeRequest(
        request_id="r1",
        new_address=Address(street="2 Oak St", city="Springfield", state="IL", zip="62701"),
        address_type=address_type,
    )
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == expected


# --- cancellation ---------------------------------------------------------------


def test_cancellation_open_claim_escalates():
    record = make_record()
    policy = make_policy(
        open_claims=[Claim(claim_number="C1", date_of_loss=REF, loss_type=LossType.collision, status=ClaimRecordStatus.open, adjuster_name="A")]
    )
    req = CancellationRequest(request_id="r1", initiated_by=InitiatedBy.insured_request, requested_cancel_date=REF)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.escalate
    assert result.action_args["reason"] == "open_claim"


def test_cancellation_backdated_escalates():
    record = make_record(received_date=REF)
    policy = make_policy()
    req = CancellationRequest(request_id="r1", initiated_by=InitiatedBy.insured_request, requested_cancel_date=REF - timedelta(days=5))
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.escalate
    assert result.action_args["reason"] == "backdated"


def test_cancellation_nonrenewal_inquiry_replies_with_info():
    record = make_record()
    policy = make_policy()
    req = CancellationRequest(request_id="r1", initiated_by=InitiatedBy.nonrenewal_inquiry)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.reply_with_info


def test_cancellation_clean_notifies_lienholder_when_present():
    record = make_record(received_date=REF)
    policy = make_policy(
        vehicles=[Vehicle(vehicle_id="v1", year=2019, make="Toyota", model="Camry", vin="5" * 17, coverage=Coverage.full, lienholder="Acme Finance")]
    )
    req = CancellationRequest(request_id="r1", initiated_by=InitiatedBy.insured_request, requested_cancel_date=REF + timedelta(days=5))
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.process_cancellation
    assert result.action_args == {"notify_lienholder": True}


def test_cancellation_missing_cancel_date_requests_info():
    record = make_record()
    policy = make_policy()
    req = CancellationRequest(request_id="r1", initiated_by=InitiatedBy.insured_request, requested_cancel_date=None)
    assert "requested_cancel_date" in req.missing_fields()
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.request_info


# --- billing -----------------------------------------------------------------


def test_billing_missing_issue_requests_info():
    record = make_record()
    policy = make_policy()
    req = BillingRequest(request_id="r1", billing_issue=None)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.request_info


def test_billing_payment_failed_still_replies_with_info():
    # payment_failed is urgent-feeling but the rulebook keeps it reply_with_info,
    # not escalate -- only global flags[] (e.g. urgent_deadline) can escalate it.
    record = make_record()
    policy = make_policy()
    req = BillingRequest(request_id="r1", billing_issue=BillingIssue.payment_failed)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.reply_with_info


# --- claim_status --------------------------------------------------------------


def test_claim_status_new_loss_routes_to_fnol():
    record = make_record()
    policy = make_policy()
    req = ClaimStatusRequest(request_id="r1", is_new_loss=True, loss_type=LossType.fire)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.route_to_fnol


def test_claim_status_existing_missing_claim_number_requests_info():
    record = make_record()
    policy = make_policy()
    req = ClaimStatusRequest(request_id="r1", is_new_loss=False, claim_number=None)
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.request_info


def test_claim_status_existing_with_claim_number_looks_up():
    record = make_record()
    policy = make_policy()
    req = ClaimStatusRequest(request_id="r1", is_new_loss=False, claim_number="CLM-1")
    result = apply_rules(record, req, policy, LookupStatus.found)
    assert result.action == Action.lookup_claim


def test_unhandled_request_type_raises():
    class Bogus:
        type = RequestType.billing

        def missing_fields(self):
            return []

    with pytest.raises(TypeError):
        apply_rules(make_record(), Bogus(), make_policy(), LookupStatus.found)
