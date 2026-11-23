"""Generate email records (the answer key): data/records.jsonl.

Each record is one email's ground-truth envelope + a single typed request,
linked to a real policy from data/policies.jsonl. Pure code, fully seeded,
no LLM involved yet.

Design: a catalog of "scenarios," one per rulebook branch (see
src/rules.py). Each scenario builds a record targeting a specific branch,
then the record is immediately run through the real apply_rules() and
checked against the branch it was supposed to hit. This is a self-check,
not a label store -- the "correct" action is never written into the
record, only verified against it at generation time.

Scope for this pass: one request per email. Multi-request bundling
(several asks in one email) is deferred -- it adds real complexity to the
self-check (which request "wins" global flags, how coverage accounting
works) and isn't needed to validate the record design.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable

from faker import Faker

from src.config import load_config, reference_date, resolve_path
from src.rules import RuleResult, apply_rules
from src.schema import (
    Action,
    Address,
    AddressChangeRequest,
    AddressType,
    BillingIssue,
    BillingRequest,
    CancellationReason,
    CancellationRequest,
    ClaimAsk,
    ClaimStatusRequest,
    ClaimantRole,
    CoverageRequested,
    DocumentType,
    EmailRecord,
    Flag,
    InitiatedBy,
    LineOfBusiness,
    LookupStatus,
    LossType,
    NoiseTag,
    Policy,
    PolicyStatus,
    ProofOfInsuranceRequest,
    RefundMethod,
    SenderRole,
    Source,
    Usage,
    VehicleAddRequest,
    VehicleRemoveReason,
    VehicleRemoveRequest,
)

# rules.py's global "inactive policy" check only fires on cancelled/lapsed
# (see src/rules.py) -- pending_cancellation is still serviced normally
# until the cancellation date hits, so it belongs in the "active" pools too.
ACTIVE_STATUSES = {PolicyStatus.active, PolicyStatus.pending_cancellation}

VIN_CHARS = "0123456789ABCDEFGHJKLMNPRSTUVWXYZ"  # no I, O, Q
VEHICLE_CATALOG = [
    ("Honda", "Accord"),
    ("Toyota", "Corolla"),
    ("Ford", "Escape"),
    ("Chevrolet", "Equinox"),
    ("Kia", "Sportage"),
    ("Mazda", "CX-5"),
]


def make_vin(rng: random.Random) -> str:
    return "".join(rng.choice(VIN_CHARS) for _ in range(17))


def make_address(fake: Faker) -> Address:
    return Address(street=fake.street_address(), city=fake.city(), state=fake.state_abbr(), zip=fake.zipcode())


# ---------------------------------------------------------------------------
# Scenario builders. Each returns a spec dict or None if no eligible policy
# exists in this run's policy pool: {policy, request, sender_role, flags,
# [policy_number_override]}.
# ---------------------------------------------------------------------------


def scn_vehicle_add_clean(rng, fake, received_date, policies):
    pool = [p for p in policies if p.line_of_business == LineOfBusiness.personal_auto and p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    make, model = rng.choice(VEHICLE_CATALOG)
    req = VehicleAddRequest(
        request_id="r1",
        year=rng.randint(2015, 2025),
        make=make,
        model=model,
        vin=make_vin(rng),
        effective_date=received_date + timedelta(days=rng.randint(1, 30)),
        coverage_requested=rng.choice([CoverageRequested.full, CoverageRequested.same_as_existing]),
        primary_driver=policy.named_insured,
        usage=rng.choice([Usage.commute, Usage.pleasure]),
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_vehicle_add_missing(rng, fake, received_date, policies):
    pool = [p for p in policies if p.line_of_business == LineOfBusiness.personal_auto and p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    make, model = rng.choice(VEHICLE_CATALOG)
    req = VehicleAddRequest(request_id="r1", make=make, model=model, usage=Usage.pleasure)
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_vehicle_add_business(rng, fake, received_date, policies):
    pool = [p for p in policies if p.line_of_business == LineOfBusiness.personal_auto and p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    make, model = rng.choice(VEHICLE_CATALOG)
    req = VehicleAddRequest(
        request_id="r1",
        year=rng.randint(2015, 2025),
        make=make,
        model=model,
        vin=make_vin(rng),
        effective_date=received_date + timedelta(days=rng.randint(1, 30)),
        usage=Usage.business,
        coverage_requested=CoverageRequested.full,
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_vehicle_add_lienholder_liability(rng, fake, received_date, policies):
    pool = [p for p in policies if p.line_of_business == LineOfBusiness.personal_auto and p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    make, model = rng.choice(VEHICLE_CATALOG)
    req = VehicleAddRequest(
        request_id="r1",
        year=rng.randint(2015, 2025),
        make=make,
        model=model,
        vin=make_vin(rng),
        effective_date=received_date + timedelta(days=rng.randint(1, 30)),
        usage=Usage.commute,
        coverage_requested=CoverageRequested.liability_only,
        lienholder=fake.company() + " Finance",
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_vehicle_remove_clean(rng, fake, received_date, policies):
    pool = [
        p
        for p in policies
        if p.line_of_business == LineOfBusiness.personal_auto and p.status in ACTIVE_STATUSES and p.vehicles
    ]
    if not pool:
        return None
    policy = rng.choice(pool)
    vehicle = rng.choice(policy.vehicles)
    req = VehicleRemoveRequest(
        request_id="r1",
        vehicle_ref=vehicle.vin,
        effective_date=received_date - timedelta(days=rng.randint(0, 10)),
        reason=rng.choice(list(VehicleRemoveReason)),
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_vehicle_remove_not_on_policy(rng, fake, received_date, policies):
    pool = [p for p in policies if p.line_of_business == LineOfBusiness.personal_auto and p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = VehicleRemoveRequest(
        request_id="r1",
        vehicle_ref=make_vin(rng),
        effective_date=received_date - timedelta(days=rng.randint(0, 10)),
        reason=rng.choice(list(VehicleRemoveReason)),
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_vehicle_remove_backdated(rng, fake, received_date, policies):
    pool = [
        p
        for p in policies
        if p.line_of_business == LineOfBusiness.personal_auto and p.status in ACTIVE_STATUSES and p.vehicles
    ]
    if not pool:
        return None
    policy = rng.choice(pool)
    vehicle = rng.choice(policy.vehicles)
    req = VehicleRemoveRequest(
        request_id="r1",
        vehicle_ref=vehicle.vin,
        effective_date=received_date - timedelta(days=rng.randint(31, 90)),
        reason=VehicleRemoveReason.sold,
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_vehicle_remove_missing(rng, fake, received_date, policies):
    pool = [p for p in policies if p.line_of_business == LineOfBusiness.personal_auto and p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = VehicleRemoveRequest(request_id="r1", reason=VehicleRemoveReason.sold)
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_poi_clean(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = ProofOfInsuranceRequest(
        request_id="r1",
        document_type=rng.choice(list(DocumentType)),
        recipient_name=fake.name(),
        recipient_contact=fake.email(),
        deadline=received_date + timedelta(days=rng.randint(3, 20)),
        additional_insured_requested=False,
    )
    return dict(policy=policy, request=req, sender_role=rng.choice([SenderRole.insured, SenderRole.lienholder]), flags=[])


def scn_poi_additional_insured(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = ProofOfInsuranceRequest(
        request_id="r1",
        document_type=DocumentType.eoi,
        recipient_name=fake.name(),
        recipient_contact=fake.email(),
        additional_insured_requested=True,
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.lienholder, flags=[])


def scn_poi_missing(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = ProofOfInsuranceRequest(request_id="r1", document_type=DocumentType.id_card)
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_address_mailing(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = AddressChangeRequest(
        request_id="r1",
        new_address=make_address(fake),
        address_type=AddressType.mailing,
        move_date=received_date + timedelta(days=rng.randint(1, 30)),
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_address_garaging(rng, fake, received_date, policies):
    pool = [p for p in policies if p.line_of_business == LineOfBusiness.personal_auto and p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = AddressChangeRequest(
        request_id="r1",
        new_address=make_address(fake),
        address_type=AddressType.garaging,
        move_date=received_date + timedelta(days=rng.randint(1, 30)),
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_address_residence_home(rng, fake, received_date, policies):
    pool = [p for p in policies if p.line_of_business == LineOfBusiness.homeowners and p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = AddressChangeRequest(
        request_id="r1",
        new_address=make_address(fake),
        address_type=AddressType.residence,
        move_date=received_date + timedelta(days=rng.randint(1, 30)),
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_address_missing(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = AddressChangeRequest(request_id="r1")
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_cancel_clean(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES and not p.open_claims]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = CancellationRequest(
        request_id="r1",
        initiated_by=InitiatedBy.insured_request,
        requested_cancel_date=received_date + timedelta(days=rng.randint(1, 20)),
        reason=rng.choice(list(CancellationReason)),
        refund_method=rng.choice(list(RefundMethod)),
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_cancel_open_claim(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES and p.open_claims]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = CancellationRequest(
        request_id="r1",
        initiated_by=InitiatedBy.insured_request,
        requested_cancel_date=received_date + timedelta(days=rng.randint(1, 20)),
        reason=rng.choice(list(CancellationReason)),
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_cancel_backdated(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES and not p.open_claims]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = CancellationRequest(
        request_id="r1",
        initiated_by=InitiatedBy.insured_request,
        requested_cancel_date=received_date - timedelta(days=rng.randint(5, 30)),
        reason=rng.choice(list(CancellationReason)),
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_cancel_nonrenewal(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES and not p.open_claims]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = CancellationRequest(request_id="r1", initiated_by=InitiatedBy.nonrenewal_inquiry)
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_cancel_missing(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES and not p.open_claims]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = CancellationRequest(request_id="r1", initiated_by=InitiatedBy.insured_request)
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_billing_clean(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    issue = rng.choice(
        [BillingIssue.premium_change_inquiry, BillingIssue.refund_status, BillingIssue.change_payment_plan, BillingIssue.autopay]
    )
    req = BillingRequest(request_id="r1", billing_issue=issue, amount_referenced=round(rng.uniform(50, 500), 2))
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_billing_payment_failed(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = BillingRequest(
        request_id="r1",
        billing_issue=BillingIssue.payment_failed,
        amount_referenced=round(rng.uniform(50, 500), 2),
        due_date=received_date + timedelta(days=rng.randint(1, 10)),
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_billing_missing(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = BillingRequest(request_id="r1")
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_claim_new_loss(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = ClaimStatusRequest(
        request_id="r1",
        is_new_loss=True,
        date_of_loss=received_date - timedelta(days=rng.randint(0, 5)),
        loss_type=rng.choice(list(LossType)),
        claimant_role=ClaimantRole.insured,
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_claim_status_check(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES and p.open_claims]
    if not pool:
        return None
    policy = rng.choice(pool)
    claim = rng.choice(policy.open_claims)
    req = ClaimStatusRequest(
        request_id="r1",
        is_new_loss=False,
        claim_number=claim.claim_number,
        ask=rng.choice(list(ClaimAsk)),
        claimant_role=ClaimantRole.insured,
    )
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


def scn_claim_status_missing_number(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status in ACTIVE_STATUSES and p.open_claims]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = ClaimStatusRequest(request_id="r1", is_new_loss=False, ask=ClaimAsk.status)
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


# Global-rule scenarios wrap a base scenario and override an envelope-level
# attribute that should win regardless of the underlying request's fields.
_GLOBAL_BASES = [scn_vehicle_add_clean, scn_address_mailing, scn_billing_clean, scn_claim_status_check, scn_poi_clean]
_GLOBAL_BASES_NON_CLAIM = [f for f in _GLOBAL_BASES if f is not scn_claim_status_check]


def scn_global_flags(rng, fake, received_date, policies):
    spec = rng.choice(_GLOBAL_BASES)(rng, fake, received_date, policies)
    if spec is None:
        return None
    spec["flags"] = [rng.choice(list(Flag))]
    return spec


def scn_global_not_found(rng, fake, received_date, policies):
    spec = rng.choice(_GLOBAL_BASES)(rng, fake, received_date, policies)
    if spec is None:
        return None
    spec["policy_number_override"] = None
    return spec


def scn_global_third_party(rng, fake, received_date, policies):
    spec = rng.choice(_GLOBAL_BASES_NON_CLAIM)(rng, fake, received_date, policies)
    if spec is None:
        return None
    spec["sender_role"] = SenderRole.third_party
    return spec


def scn_global_inactive_policy(rng, fake, received_date, policies):
    pool = [p for p in policies if p.status.value in ("cancelled", "lapsed")]
    if not pool:
        return None
    policy = rng.choice(pool)
    req = BillingRequest(request_id="r1", billing_issue=BillingIssue.premium_change_inquiry)
    return dict(policy=policy, request=req, sender_role=SenderRole.insured, flags=[])


@dataclass
class Scenario:
    name: str
    weight: float
    build: Callable
    expected: Action


SCENARIOS: list[Scenario] = [
    Scenario("vehicle_add_clean", 3, scn_vehicle_add_clean, Action.process_endorsement),
    Scenario("vehicle_add_missing", 1, scn_vehicle_add_missing, Action.request_info),
    Scenario("vehicle_add_business", 1, scn_vehicle_add_business, Action.escalate),
    Scenario("vehicle_add_lienholder_liability", 1, scn_vehicle_add_lienholder_liability, Action.request_info),
    Scenario("vehicle_remove_clean", 3, scn_vehicle_remove_clean, Action.process_endorsement),
    Scenario("vehicle_remove_not_on_policy", 1, scn_vehicle_remove_not_on_policy, Action.request_info),
    Scenario("vehicle_remove_backdated", 1, scn_vehicle_remove_backdated, Action.escalate),
    Scenario("vehicle_remove_missing", 1, scn_vehicle_remove_missing, Action.request_info),
    Scenario("poi_clean", 3, scn_poi_clean, Action.issue_document),
    Scenario("poi_additional_insured", 1, scn_poi_additional_insured, Action.escalate),
    Scenario("poi_missing", 1, scn_poi_missing, Action.request_info),
    Scenario("address_mailing", 2, scn_address_mailing, Action.update_address),
    Scenario("address_garaging", 2, scn_address_garaging, Action.rerate_and_update),
    Scenario("address_residence_home", 1, scn_address_residence_home, Action.escalate),
    Scenario("address_missing", 1, scn_address_missing, Action.request_info),
    Scenario("cancel_clean", 2, scn_cancel_clean, Action.process_cancellation),
    Scenario("cancel_open_claim", 1, scn_cancel_open_claim, Action.escalate),
    Scenario("cancel_backdated", 1, scn_cancel_backdated, Action.escalate),
    Scenario("cancel_nonrenewal", 1, scn_cancel_nonrenewal, Action.reply_with_info),
    Scenario("cancel_missing", 1, scn_cancel_missing, Action.request_info),
    Scenario("billing_clean", 3, scn_billing_clean, Action.reply_with_info),
    Scenario("billing_payment_failed", 1, scn_billing_payment_failed, Action.reply_with_info),
    Scenario("billing_missing", 1, scn_billing_missing, Action.request_info),
    Scenario("claim_new_loss", 2, scn_claim_new_loss, Action.route_to_fnol),
    Scenario("claim_status_check", 2, scn_claim_status_check, Action.lookup_claim),
    Scenario("claim_status_missing_number", 1, scn_claim_status_missing_number, Action.request_info),
    Scenario("global_flags", 1, scn_global_flags, Action.escalate),
    Scenario("global_not_found", 1, scn_global_not_found, Action.request_info),
    Scenario("global_third_party", 1, scn_global_third_party, Action.escalate),
    Scenario("global_inactive_policy", 1, scn_global_inactive_policy, Action.escalate),
]


# ---------------------------------------------------------------------------
# Envelope assembly -- mechanical parts shared by every record
# ---------------------------------------------------------------------------


def maybe_typo(rng: random.Random, policy_number: str) -> tuple[str, NoiseTag | None]:
    # Cosmetic corruption only (case, dash, hedging) -- never a digit. A real
    # exact-match lookup can't resolve a digit that's actually wrong, which
    # would make the ground truth's "lookup_status: found" assumption
    # unachievable by any agent, however good. The genuinely-unresolvable
    # case is already covered separately by the global_not_found scenario.
    if rng.random() < 0.2:
        corrupted = policy_number.lower().replace("-", "")
        suffix = rng.choice([" i think", ", not sure", ""])
        return corrupted + suffix, NoiseTag.typo_policy_number
    return policy_number, None


def assign_noise(rng: random.Random) -> list[NoiseTag]:
    tags = []
    if rng.random() < 0.15:
        tags.append(NoiseTag.quoted_thread)
    if rng.random() < 0.2:
        tags.append(NoiseTag.relative_date)
    if rng.random() < 0.25:
        tags.append(NoiseTag.signature_block)
    if rng.random() < 0.1:
        tags.append(NoiseTag.off_topic)
    return tags


def build_envelope(rng, fake, received_date, index, spec) -> tuple[EmailRecord, RuleResult]:
    policy: Policy | None = spec["policy"]
    request = spec["request"]

    if "policy_number_override" in spec:
        policy_number = spec["policy_number_override"]
        policy_number_as_written = None
        noise: list[NoiseTag] = []
        lookup_status = LookupStatus.not_found
        rule_policy = None
    else:
        policy_number = policy.policy_number
        policy_number_as_written, typo_tag = maybe_typo(rng, policy_number)
        noise = [typo_tag] if typo_tag else []
        lookup_status = LookupStatus.found
        rule_policy = policy

    noise = list({*noise, *assign_noise(rng)})

    record = EmailRecord(
        email_id=f"E{index:05d}",
        received_date=received_date,
        sender_email=fake.email(),
        sender_role=spec["sender_role"],
        policy_number=policy_number,
        policy_number_as_written=policy_number_as_written,
        flags=spec["flags"],
        requests=[request],
        source=Source.generated,
        noise=noise,
    )

    result = apply_rules(record, request, rule_policy, lookup_status)
    return record, result


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def load_policies(path) -> list[Policy]:
    policies = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            policies.append(Policy.model_validate_json(line))
    return policies


def generate_records(n: int, seed: int, ref: date, policies: list[Policy]):
    rng = random.Random(seed)
    fake = Faker()
    fake.seed_instance(seed)

    by_name = {s.name: s for s in SCENARIOS}
    names = list(by_name.keys())
    weights = [by_name[n_].weight for n_ in names]

    plan = list(names)
    remaining = max(0, n - len(plan))
    plan += rng.choices(names, weights=weights, k=remaining)
    rng.shuffle(plan)
    plan = plan[:n]

    records: list[EmailRecord] = []
    coverage = {name: 0 for name in names}
    action_counts: dict[str, int] = {}
    mismatches: list[tuple[str, str, str]] = []
    skipped: list[str] = []

    index = 1
    for name in plan:
        scenario = by_name[name]
        received_date = ref - timedelta(days=rng.randint(0, 45))
        spec = None
        for _ in range(5):
            spec = scenario.build(rng, fake, received_date, policies)
            if spec is not None:
                break
        if spec is None:
            skipped.append(name)
            continue

        record, result = build_envelope(rng, fake, received_date, index, spec)
        coverage[name] += 1
        action_counts[result.action.value] = action_counts.get(result.action.value, 0) + 1
        if result.action != scenario.expected:
            mismatches.append((name, result.action.value, scenario.expected.value))
        records.append(record)
        index += 1

    return records, coverage, action_counts, mismatches, skipped


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=config["generation"]["n_records"])
    parser.add_argument("--seed", type=int, default=config["seed"])
    args = parser.parse_args()

    ref = reference_date(config)
    policies_path = resolve_path(config, "policies")
    policies = load_policies(policies_path)

    records, coverage, action_counts, mismatches, skipped = generate_records(args.n, args.seed, ref, policies)

    out_path = resolve_path(config, "records")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")

    print(f"generated {len(records)} records (requested {args.n})")
    print("  scenario coverage:")
    for name, count in coverage.items():
        print(f"    {name}: {count}")
    print("  action distribution:", action_counts)
    if skipped:
        print(f"  SKIPPED (no eligible policy in pool): {skipped}")
    if mismatches:
        print(f"  MISMATCHES ({len(mismatches)}) -- scenario vs rules.py disagreement:")
        for name, actual, expected in mismatches:
            print(f"    {name}: got {actual}, expected {expected}")
    else:
        print("  no mismatches: every scenario's record resolved to its intended action")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
