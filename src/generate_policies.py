"""Generate a fake policy database: data/policies.jsonl.

Pure code, fully seeded. Dates are computed relative to the fixed
`generation.reference_date` in config.yaml, not the real calendar date, so
reruns with the same seed are byte-identical regardless of when they run.
"""

from __future__ import annotations

import argparse
import random
from datetime import date, timedelta

from faker import Faker

from src.config import load_config, reference_date, resolve_path
from src.schema import (
    Address,
    BillingInfo,
    Claim,
    ClaimRecordStatus,
    Driver,
    LineOfBusiness,
    LossType,
    Mortgagee,
    Policy,
    PolicyStatus,
    Coverage,
    Vehicle,
)

VIN_CHARS = "0123456789ABCDEFGHJKLMNPRSTUVWXYZ"  # no I, O, Q

VEHICLE_CATALOG = [
    ("Honda", "Civic"),
    ("Honda", "CR-V"),
    ("Toyota", "Camry"),
    ("Toyota", "RAV4"),
    ("Ford", "F-150"),
    ("Ford", "Explorer"),
    ("Chevrolet", "Silverado"),
    ("Chevrolet", "Malibu"),
    ("Nissan", "Altima"),
    ("Jeep", "Grand Cherokee"),
    ("Subaru", "Outback"),
    ("Hyundai", "Elantra"),
]

DRIVER_RELATIONSHIPS = ["spouse", "child", "other"]
PAYMENT_PLANS = ["monthly", "semi_annual", "annual"]

# Status mix: mostly active, with enough non-active to exercise the
# "inactive policy -> escalate" rule branch downstream.
STATUS_WEIGHTS = [
    (PolicyStatus.active, 0.78),
    (PolicyStatus.pending_cancellation, 0.05),
    (PolicyStatus.cancelled, 0.12),
    (PolicyStatus.lapsed, 0.05),
]

# auto:home mix. Auto is weighted up because 2 of 7 request types
# (vehicle_add, vehicle_remove) only apply to auto policies.
LOB_WEIGHTS = [
    (LineOfBusiness.personal_auto, 0.65),
    (LineOfBusiness.homeowners, 0.35),
]

# Loss type depends on what can actually happen to the insured thing.
# collision doesn't apply to a house; water isn't a real auto peril.
AUTO_LOSS_WEIGHTS = [
    (LossType.collision, 0.5),
    (LossType.theft, 0.2),
    (LossType.fire, 0.1),
    (LossType.hail, 0.1),
    (LossType.other, 0.1),
]
HOME_LOSS_WEIGHTS = [
    (LossType.water, 0.35),
    (LossType.fire, 0.2),
    (LossType.hail, 0.2),
    (LossType.theft, 0.15),
    (LossType.other, 0.1),
]

TERM_MONTHS = {
    LineOfBusiness.personal_auto: 6,
    LineOfBusiness.homeowners: 12,
}


def weighted_choice(rng: random.Random, weights: list[tuple]) -> object:
    items, probs = zip(*weights)
    return rng.choices(items, weights=probs, k=1)[0]


def make_vin(rng: random.Random) -> str:
    return "".join(rng.choice(VIN_CHARS) for _ in range(17))


def make_address(fake: Faker) -> Address:
    return Address(
        street=fake.street_address(),
        city=fake.city(),
        state=fake.state_abbr(),
        zip=fake.zipcode(),
    )


def make_term(rng: random.Random, ref: date, lob: LineOfBusiness, status: PolicyStatus) -> tuple[date, date]:
    term_days = TERM_MONTHS[lob] * 30
    if status in (PolicyStatus.cancelled, PolicyStatus.lapsed):
        # term_end clearly in the past relative to ref
        start_offset = rng.randint(term_days + 1, term_days + 180)
    else:
        # term_end in force (on or after ref), or about to expire
        start_offset = rng.randint(0, term_days - 1)
    term_start = ref - timedelta(days=start_offset)
    term_end = term_start + timedelta(days=term_days)
    return term_start, term_end


def make_vehicle(rng: random.Random, fake: Faker, vehicle_id: str) -> Vehicle:
    make, model = rng.choice(VEHICLE_CATALOG)
    has_lienholder = rng.random() < 0.35
    return Vehicle(
        vehicle_id=vehicle_id,
        year=rng.randint(2008, 2025),
        make=make,
        model=model,
        vin=make_vin(rng),
        garaging_address=None,  # same as mailing unless noted otherwise
        coverage=weighted_choice(rng, [(Coverage.full, 0.7), (Coverage.liability_only, 0.3)]),
        lienholder=fake.company() + " Auto Finance" if has_lienholder else None,
    )


def make_driver(rng: random.Random, fake: Faker) -> Driver:
    relationship = rng.choice(DRIVER_RELATIONSHIPS)
    return Driver(name=fake.name(), relationship=relationship)


def make_billing(rng: random.Random, ref: date) -> BillingInfo:
    plan = rng.choice(PAYMENT_PLANS)
    next_due = ref + timedelta(days=rng.randint(-10, 45))
    return BillingInfo(
        payment_plan=plan,
        autopay=rng.random() < 0.55,
        next_due_date=next_due,
        premium_amount=round(rng.uniform(80, 400), 2),
        past_due=rng.random() < 0.08,
    )


def make_claim(rng: random.Random, fake: Faker, ref: date, claim_number: str, lob: LineOfBusiness) -> Claim:
    loss_date = ref - timedelta(days=rng.randint(5, 120))
    loss_weights = AUTO_LOSS_WEIGHTS if lob == LineOfBusiness.personal_auto else HOME_LOSS_WEIGHTS
    return Claim(
        claim_number=claim_number,
        date_of_loss=loss_date,
        loss_type=weighted_choice(rng, loss_weights),
        status=weighted_choice(
            rng,
            [(ClaimRecordStatus.open, 0.7), (ClaimRecordStatus.closed, 0.15),
             (ClaimRecordStatus.paid, 0.1), (ClaimRecordStatus.denied, 0.05)],
        ),
        adjuster_name=fake.name(),
    )


def generate_policy(rng: random.Random, fake: Faker, ref: date, index: int) -> Policy:
    lob = weighted_choice(rng, LOB_WEIGHTS)
    status = weighted_choice(rng, STATUS_WEIGHTS)
    prefix = "PA" if lob == LineOfBusiness.personal_auto else "HO"
    policy_number = f"{prefix}-{index:07d}"

    term_start, term_end = make_term(rng, ref, lob, status)
    mailing_address = make_address(fake)

    vehicles: list[Vehicle] = []
    drivers: list[Driver] = []
    property_address = None
    mortgagee = None

    if lob == LineOfBusiness.personal_auto:
        n_vehicles = weighted_choice(rng, [(1, 0.55), (2, 0.35), (3, 0.1)])
        vehicles = [make_vehicle(rng, fake, f"V{i+1}") for i in range(n_vehicles)]
        n_drivers = weighted_choice(rng, [(0, 0.4), (1, 0.4), (2, 0.2)])
        drivers = [make_driver(rng, fake) for _ in range(n_drivers)]
    else:
        property_address = mailing_address
        if rng.random() < 0.5:
            mortgagee = Mortgagee(name=fake.company() + " Mortgage", loan_number=str(rng.randint(10**8, 10**9 - 1)))

    n_claims = weighted_choice(rng, [(0, 0.8), (1, 0.15), (2, 0.05)])
    open_claims = [
        make_claim(rng, fake, ref, f"CLM-{rng.randint(100000, 999999)}", lob) for _ in range(n_claims)
    ]

    return Policy(
        policy_number=policy_number,
        line_of_business=lob,
        status=status,
        named_insured=fake.name(),
        term_start=term_start,
        term_end=term_end,
        mailing_address=mailing_address,
        vehicles=vehicles,
        drivers=drivers,
        property_address=property_address,
        mortgagee=mortgagee,
        billing=make_billing(rng, ref),
        open_claims=open_claims,
    )


def generate_policies(n: int, seed: int, ref: date) -> list[Policy]:
    rng = random.Random(seed)
    fake = Faker()
    fake.seed_instance(seed)
    return [generate_policy(rng, fake, ref, i + 1) for i in range(n)]


def summarize(policies: list[Policy]) -> None:
    print(f"generated {len(policies)} policies")
    by_lob: dict[str, int] = {}
    by_status: dict[str, int] = {}
    n_with_claims = 0
    loss_by_lob: dict[str, dict[str, int]] = {}
    for p in policies:
        by_lob[p.line_of_business.value] = by_lob.get(p.line_of_business.value, 0) + 1
        by_status[p.status.value] = by_status.get(p.status.value, 0) + 1
        if p.open_claims:
            n_with_claims += 1
        for claim in p.open_claims:
            bucket = loss_by_lob.setdefault(p.line_of_business.value, {})
            bucket[claim.loss_type.value] = bucket.get(claim.loss_type.value, 0) + 1
    print("  by line_of_business:", by_lob)
    print("  by status:", by_status)
    print("  with open_claims:", n_with_claims)
    print("  claim loss_type by line_of_business:", loss_by_lob)


def main() -> None:
    config = load_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=config["generation"]["n_policies"])
    parser.add_argument("--seed", type=int, default=config["seed"])
    args = parser.parse_args()

    ref = reference_date(config)
    policies = generate_policies(args.n, args.seed, ref)

    out_path = resolve_path(config, "policies")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for p in policies:
            f.write(p.model_dump_json() + "\n")

    summarize(policies)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
