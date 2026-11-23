"""Pydantic models for the policy DB, email records (answer key), and agent output.

Field requiredness (per README) is about what's needed to *complete* a request,
not what a generated record must contain. A record can legitimately have a
required field set to None -- that's the customer not having said it, and it's
what should drive the agent to `request_info`. Each request type exposes
`missing_fields()` to compute that from its own required set.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Annotated, ClassVar, Literal, Union

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class LineOfBusiness(str, Enum):
    personal_auto = "personal_auto"
    homeowners = "homeowners"


class PolicyStatus(str, Enum):
    active = "active"
    pending_cancellation = "pending_cancellation"
    cancelled = "cancelled"
    lapsed = "lapsed"


class Coverage(str, Enum):
    liability_only = "liability_only"
    full = "full"


class SenderRole(str, Enum):
    insured = "insured"
    agent_broker = "agent_broker"
    lienholder = "lienholder"
    third_party = "third_party"


class Flag(str, Enum):
    attorney_mentioned = "attorney_mentioned"
    doi_complaint = "doi_complaint"
    injury = "injury"
    urgent_deadline = "urgent_deadline"


class Source(str, Enum):
    generated = "generated"
    handwritten = "handwritten"


class NoiseTag(str, Enum):
    quoted_thread = "quoted_thread"
    typo_policy_number = "typo_policy_number"
    relative_date = "relative_date"
    signature_block = "signature_block"
    off_topic = "off_topic"


class RequestType(str, Enum):
    vehicle_add = "vehicle_add"
    vehicle_remove = "vehicle_remove"
    proof_of_insurance = "proof_of_insurance"
    address_change = "address_change"
    cancellation = "cancellation"
    billing = "billing"
    claim_status = "claim_status"


class CoverageRequested(str, Enum):
    liability_only = "liability_only"
    full = "full"
    same_as_existing = "same_as_existing"


class Usage(str, Enum):
    commute = "commute"
    pleasure = "pleasure"
    business = "business"


class VehicleRemoveReason(str, Enum):
    sold = "sold"
    totaled = "totaled"
    traded_in = "traded_in"
    other = "other"


class DocumentType(str, Enum):
    id_card = "id_card"
    dec_page = "dec_page"
    eoi = "eoi"


class AddressType(str, Enum):
    mailing = "mailing"
    garaging = "garaging"
    residence = "residence"


class InitiatedBy(str, Enum):
    insured_request = "insured_request"
    nonrenewal_inquiry = "nonrenewal_inquiry"


class CancellationReason(str, Enum):
    switched_carrier = "switched_carrier"
    sold_vehicle = "sold_vehicle"
    moved = "moved"
    cost = "cost"
    other = "other"


class RefundMethod(str, Enum):
    check = "check"
    original_payment = "original_payment"
    unspecified = "unspecified"


class BillingIssue(str, Enum):
    premium_change_inquiry = "premium_change_inquiry"
    payment_failed = "payment_failed"
    refund_status = "refund_status"
    change_payment_plan = "change_payment_plan"
    autopay = "autopay"


class LossType(str, Enum):
    collision = "collision"
    theft = "theft"
    water = "water"
    hail = "hail"
    fire = "fire"
    other = "other"


class ClaimantRole(str, Enum):
    insured = "insured"
    third_party = "third_party"


class ClaimAsk(str, Enum):
    status = "status"
    payment_timing = "payment_timing"
    rental_car = "rental_car"
    submit_documents = "submit_documents"


class ClaimRecordStatus(str, Enum):
    open = "open"
    closed = "closed"
    paid = "paid"
    denied = "denied"


class LookupStatus(str, Enum):
    found = "found"
    not_found = "not_found"
    lob_mismatch = "lob_mismatch"


class Action(str, Enum):
    process_endorsement = "process_endorsement"
    issue_document = "issue_document"
    update_address = "update_address"
    rerate_and_update = "rerate_and_update"
    process_cancellation = "process_cancellation"
    reply_with_info = "reply_with_info"
    lookup_claim = "lookup_claim"
    route_to_fnol = "route_to_fnol"
    request_info = "request_info"
    escalate = "escalate"


class Route(str, Enum):
    auto = "auto"
    review = "review"
    human = "human"


# ---------------------------------------------------------------------------
# Shared value objects
# ---------------------------------------------------------------------------


class Address(BaseModel):
    street: str
    city: str
    state: str
    zip: str


class Vehicle(BaseModel):
    vehicle_id: str
    year: int
    make: str
    model: str
    vin: str
    garaging_address: Address | None = None
    coverage: Coverage
    lienholder: str | None = None


class Driver(BaseModel):
    name: str
    relationship: str


class Mortgagee(BaseModel):
    name: str
    loan_number: str


class BillingInfo(BaseModel):
    payment_plan: str
    autopay: bool
    next_due_date: date
    premium_amount: float
    past_due: bool


class Claim(BaseModel):
    claim_number: str
    date_of_loss: date
    loss_type: LossType
    status: ClaimRecordStatus
    adjuster_name: str


# ---------------------------------------------------------------------------
# Policy (system of record)
# ---------------------------------------------------------------------------


class Policy(BaseModel):
    policy_number: str
    line_of_business: LineOfBusiness
    status: PolicyStatus
    named_insured: str
    term_start: date
    term_end: date
    mailing_address: Address

    vehicles: list[Vehicle] = Field(default_factory=list)
    drivers: list[Driver] = Field(default_factory=list)

    property_address: Address | None = None
    mortgagee: Mortgagee | None = None

    billing: BillingInfo
    open_claims: list[Claim] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Requests (answer key) -- one class per type
# ---------------------------------------------------------------------------


class RequestBase(BaseModel):
    """Common base. Subclasses declare their own required-field set."""

    _required: ClassVar[tuple[str, ...]] = ()

    request_id: str

    def missing_fields(self) -> list[str]:
        return [f for f in self._required if getattr(self, f) is None]


class VehicleAddRequest(RequestBase):
    _required = ("year", "make", "model", "vin", "effective_date")

    type: Literal[RequestType.vehicle_add] = RequestType.vehicle_add
    year: int | None = None
    make: str | None = None
    model: str | None = None
    vin: str | None = None
    effective_date: date | None = None
    coverage_requested: CoverageRequested | None = None
    lienholder: str | None = None
    primary_driver: str | None = None
    usage: Usage | None = None
    garaging_address: Address | None = None


class VehicleRemoveRequest(RequestBase):
    _required = ("vehicle_ref", "effective_date")

    type: Literal[RequestType.vehicle_remove] = RequestType.vehicle_remove
    vehicle_ref: str | None = None
    effective_date: date | None = None
    reason: VehicleRemoveReason | None = None


class ProofOfInsuranceRequest(RequestBase):
    _required = ("document_type", "recipient_name", "recipient_contact")

    type: Literal[RequestType.proof_of_insurance] = RequestType.proof_of_insurance
    document_type: DocumentType | None = None
    recipient_name: str | None = None
    recipient_contact: str | None = None
    loan_number: str | None = None
    deadline: date | None = None
    additional_insured_requested: bool | None = None


class AddressChangeRequest(RequestBase):
    _required = ("new_address", "address_type")

    type: Literal[RequestType.address_change] = RequestType.address_change
    new_address: Address | None = None
    address_type: AddressType | None = None
    move_date: date | None = None


class CancellationRequest(RequestBase):
    _required = ("initiated_by",)

    type: Literal[RequestType.cancellation] = RequestType.cancellation
    initiated_by: InitiatedBy | None = None
    requested_cancel_date: date | None = None
    reason: CancellationReason | None = None
    refund_method: RefundMethod | None = None

    def missing_fields(self) -> list[str]:
        missing = super().missing_fields()
        if self.initiated_by == InitiatedBy.insured_request and self.requested_cancel_date is None:
            missing.append("requested_cancel_date")
        return missing


class BillingRequest(RequestBase):
    _required = ("billing_issue",)

    type: Literal[RequestType.billing] = RequestType.billing
    billing_issue: BillingIssue | None = None
    amount_referenced: float | None = None
    due_date: date | None = None
    invoice_number: str | None = None


class ClaimStatusRequest(RequestBase):
    _required = ("is_new_loss",)

    type: Literal[RequestType.claim_status] = RequestType.claim_status
    is_new_loss: bool | None = None
    claim_number: str | None = None
    date_of_loss: date | None = None
    loss_type: LossType | None = None
    claimant_role: ClaimantRole | None = None
    ask: ClaimAsk | None = None

    def missing_fields(self) -> list[str]:
        missing = super().missing_fields()
        if self.is_new_loss is False and self.claim_number is None:
            missing.append("claim_number")
        return missing


AnyRequest = Annotated[
    Union[
        VehicleAddRequest,
        VehicleRemoveRequest,
        ProofOfInsuranceRequest,
        AddressChangeRequest,
        CancellationRequest,
        BillingRequest,
        ClaimStatusRequest,
    ],
    Field(discriminator="type"),
]

REQUEST_TYPE_MODELS: dict[RequestType, type[RequestBase]] = {
    RequestType.vehicle_add: VehicleAddRequest,
    RequestType.vehicle_remove: VehicleRemoveRequest,
    RequestType.proof_of_insurance: ProofOfInsuranceRequest,
    RequestType.address_change: AddressChangeRequest,
    RequestType.cancellation: CancellationRequest,
    RequestType.billing: BillingRequest,
    RequestType.claim_status: ClaimStatusRequest,
}


# ---------------------------------------------------------------------------
# Email record: envelope (one per email) -- this + requests is the answer key
# ---------------------------------------------------------------------------


class EmailRecord(BaseModel):
    email_id: str
    received_date: date
    sender_email: str
    sender_role: SenderRole
    policy_number: str | None = None
    policy_number_as_written: str | None = None
    flags: list[Flag] = Field(default_factory=list)
    requests: list[AnyRequest] = Field(default_factory=list)
    source: Source
    noise: list[NoiseTag] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Generated email text (data/emails.jsonl) -- the LLM's only output: prose.
# Everything else about the email is already decided by its EmailRecord.
# ---------------------------------------------------------------------------


class GeneratedEmail(BaseModel):
    email_id: str
    # Envelope metadata, not body content -- a real inbox always knows an
    # email's received timestamp independent of what's written in it. Needed
    # so Stage 2 can resolve dates the customer wrote without a year (e.g.
    # "October 7th") against the correct absolute year instead of guessing.
    received_date: date
    subject: str
    body: str


# ---------------------------------------------------------------------------
# Agent output: the work ticket (stages 1-3 write this; not generated data)
# ---------------------------------------------------------------------------


class TicketRequest(BaseModel):
    type: RequestType
    source_span: str
    fields: dict
    missing_fields: list[str] = Field(default_factory=list)

    # rules.py decides these per request, not per email -- a single email
    # can bundle a clean auto-approvable ask with one that needs escalation.
    action: Action
    action_args: dict = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)
    confidence: float
    route: Route


class Ticket(BaseModel):
    email_id: str
    policy_number: str | None
    inferred_line_of_business: LineOfBusiness | None
    sender_role: SenderRole
    flags: list[Flag] = Field(default_factory=list)
    requests: list[TicketRequest] = Field(default_factory=list)

    lookup_status: LookupStatus
    # Email-level rollups of the per-request values above: confidence is the
    # minimum across requests, route is the worst case (human > review > auto).
    confidence: float
    route: Route
