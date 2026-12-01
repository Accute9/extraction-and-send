# Servicing Inbox Agent: Deployment-Readiness Evaluation

An LLM agent that triages personal-lines insurance servicing emails into structured work tickets, plus an evaluation suite that answers the question a customer actually asks before launch:

> **Which request types can we safely automate, which need human review, and which should stay with people?**

All data is synthetic. This is not affiliated with, and makes no claims about, any company's system or numbers.

---

## TL;DR

These are from the held-out **test** split (60 emails, 61 requests), one run, commit `1d20a8e`: 91.8% action accuracy, ECE 0.066. Per type, n runs 2–12 — too small to put real confidence behind, so read "Recommendation" as a direction, not a verdict. The bottom line hasn't moved: don't auto-route anything yet.

| Request type | Recommendation | Auto-handled @ threshold 0.8 | Accuracy on auto-handled | Main failure mode |
|---|---|---|---|---|
| Vehicle add | Looks clean, n too small to trust | 11/11 | 100% | none seen (n=11) |
| Vehicle remove | Looks clean, n too small to trust | 11/11 | 100% | none seen (n=11) |
| Address change | Looks clean, n too small to trust | 7/7 | 100% | none seen (n=7) |
| Claim status | Review — confidence caught the one miss | 6/7 | 100% | hallucinated `claim_number`, floored to confidence 0 by the grounding check, never reached auto |
| Billing | Review | 11/11 | 91% | model guesses a specific `billing_issue` from vague phrasing instead of asking the customer to clarify |
| Cancellation | Review | 12/12 | 83% | nonrenewal vs. insured-initiated phrasing confused; a backdated cancel date missed on extraction |
| Proof of insurance | Review, n=2 | 2/2 | 50% | a leftover `urgent_deadline` false positive fires the global escalate rule even when every field came back right |

Full writeup: [`memo/MEMO.md`](memo/MEMO.md) — it's written against an earlier commit, so the numbers there are lower, but the conclusion still holds.

---

## The problem

Insurers receive large volumes of servicing email: add a car, send proof of insurance to a lender, change an address, cancel, ask about a bill, check on a claim. Today people read each one, work out what is being asked, gather the details, and either complete the task or route it.

This agent does the reading and deciding. Its output is a **work ticket**: what the customer wants, the extracted details, what is missing, the action the procedure calls for, and whether it is safe to handle automatically.

Executing the ticket (logging into a policy system, making the change, replying to the customer) is out of scope.

---

## Pipeline

```
email
  │
  ├─ Stage 1 (LLM)   split + classify
  │                  → requests[] with type and source span
  │                  → policy_number, sender_role, flags, inferred_line_of_business
  │
  ├─ Lookup (code)   fake policy database, keyed by policy_number
  │                  → line_of_business, status, vehicles/property, lienholder, open claims
  │
  ├─ Stage 2 (LLM)   extract fields, one call per request, type-specific schema
  │
  └─ Stage 3 (code)  rulebook
                     → action, missing_fields, route (auto | review | human)
```

Design choices:

- **The LLM reads; code decides.** Applying the procedure is deterministic and auditable. The model only handles the messy language.
- **Email facts vs. system facts.** Whatever the customer wrote is extracted from the email. Whatever the insurer already knows (line of business, open claims, lienholders) comes from the policy lookup.
- **Errors are traceable to a stage.** A wrong ticket can be traced to a misclassified request, a wrong field, or a failed lookup.
- **Confidence comes from agreement.** Each email is run k=5 times, and confidence is how often the runs agree. The model is never asked how sure it is.

---

## Design decisions that changed

The choices above aren't the first thing I tried — they're what survived contact with evidence. The ones worth calling out:

- **Model choice came from a comparison tool, not a vibe.** `gpt-4o-mini` was the first pick for both stages — cheap, same provider as the email writer. `compare_stage1_models.py` on a 20-email/k=5 sample showed it was *confidently wrong*: 73% flags accuracy against 96% self-agreement confidence, a 23-point gap, plus a 27% false-positive rate on `urgent_deadline`. That gap kills the whole premise of this project, which is that confidence should predict correctness. `claude-haiku-4.5` on the same sample: 93% accuracy, a 5-point gap. `compare_stage2_models.py` found the same pattern for extraction (97%/7% vs. 91%/20% hallucination rate). Switched both stages (`d0b9198`, `ea807ee`).

- **Self-agreement wasn't measuring what I thought it was.** Early k=5 runs all used the same temperature, so "agreement" partly just meant replaying a near-deterministic call five times — it couldn't tell confident-and-right from confident-and-wrong. Changed the canonical run to temperature=0 and the other k-1 runs to temperature=1.0, so disagreement reflects actual uncertainty instead of sampling noise (`817a396`). It moved ECE a little (0.155→0.149) but didn't fix the underlying problem — that's the finding `MEMO.md` is built around.

- **Added a second confidence signal after self-agreement missed a hallucination.** All 5 runs can agree on a value that isn't in the email at all — that's not something self-agreement catches by design. Once I saw this happen (a confidently invented `claim_number`), I added a grounding check that verifies extracted values actually appear in the source text and floors confidence to 0 when they don't (`f738381`, expanded in `817a396`). That's the mechanism behind failure gallery item 5.

- **The confidence threshold is still a placeholder on purpose.** The plan was: calibrate, pick a threshold, gate auto-routing on it. The data didn't support that — confidence saturates near 1.0 almost regardless of correctness, so no threshold cleanly separates right from wrong. Rather than pick a number anyway, `config.yaml` still says so directly (`# Placeholder ... not a considered number yet`), and `MEMO.md`'s standing recommendation is not to auto-route on it.

- **`urgent_deadline` took three attempts.** The first wording over-fired on billing emails. Widening the check showed it wasn't billing-specific — it fired on any email where the customer worried about the exact outcome their own request would resolve (e.g. "worried coverage will lapse" on an email that's already reporting the payment failure causing that). Reworded to require a consequence *external* to the request itself. Calibration ECE went 0.149→0.125→0.025 across the three passes, and the last fix was checked against a held-out test split before trusting it (`68da86f`, `704515d`, `1d20a8e`).

- **Generated emails gave the classifier nothing to recover `sender_role` from.** A lienholder email was misclassified as third-party because the generated text read exactly like the insured writing in first person — no signal anywhere. Added per-role voice hints to the email generator and regenerated only the 47 affected records, not all 600 (`160f33d`).

---

## Data

Generated in this order, because each step depends on the previous one:

1. **Policies:** a fake policy database (`data/policies.jsonl`)
2. **Records:** structured email records that each point to a policy (`data/records.jsonl`). These are the answer key.
3. **Rulebook labels:** the correct action for each request, computed from record + policy by `rules.py`
4. **Emails:** an LLM writes a messy email from each record (`data/emails.jsonl`)
5. **Validation:** code checks that every field value that should appear in the email actually does. Failures are regenerated.
6. **Hand-written hard set:** about 30 emails written by hand (`data/handwritten/`), reported separately

Because labels come from the record and not from an LLM labeling emails afterward, the answer key is correct by construction, provided step 5 passes.

---

## Schema

Fields are listed in the order they're generated or extracted. **Bold** fields are required for that request type; the rest are optional.

### 1. Policy record (system of record)

| # | Field | Type | Notes |
|---|---|---|---|
| 1 | `policy_number` | str | Format `PA-#######` (auto) or `HO-#######` (home) |
| 2 | `line_of_business` | enum | `personal_auto`, `homeowners` |
| 3 | `status` | enum | `active`, `pending_cancellation`, `cancelled`, `lapsed` |
| 4 | `named_insured` | str | Person on the policy |
| 5 | `term_start` | date | ISO `YYYY-MM-DD` |
| 6 | `term_end` | date | |
| 7 | `mailing_address` | Address | `{street, city, state, zip}` |
| 8 | `vehicles[]` | list | Auto only: `{vehicle_id, year, make, model, vin, garaging_address, coverage, lienholder}` |
| 9 | `drivers[]` | list | Auto only: `{name, relationship}` |
| 10 | `property_address` | Address | Home only |
| 11 | `mortgagee` | obj \| null | Home only: `{name, loan_number}` |
| 12 | `billing` | obj | `{payment_plan, autopay, next_due_date, premium_amount, past_due}` |
| 13 | `open_claims[]` | list | `{claim_number, date_of_loss, loss_type, status, adjuster_name}` |

`coverage` enum: `liability_only`, `full` (liability + comprehensive + collision).

### 2. Email record: envelope (one per email)

| # | Field | Type | Notes |
|---|---|---|---|
| 1 | `email_id` | str | |
| 2 | `received_date` | date | Needed to resolve "this Saturday", "next week" |
| 3 | `sender_email` | str | |
| 4 | `sender_role` | enum | `insured`, `agent_broker`, `lienholder`, `third_party` |
| 5 | `policy_number` | str \| null | Normalized ground truth; null if not in email |
| 6 | `policy_number_as_written` | str \| null | e.g. `"PA4417092 i think"`, used by the generator |
| 7 | `flags[]` | list[enum] | `attorney_mentioned`, `doi_complaint`, `injury`, `urgent_deadline` |
| 8 | `requests[]` | list | One or more requests, see below |
| 9 | `source` | enum | `generated`, `handwritten` |
| 10 | `noise[]` | list[str] | Generation metadata for slicing results: `quoted_thread`, `typo_policy_number`, `relative_date`, `signature_block`, `off_topic` |

### 3. Requests (one schema per type)

Every request starts with `request_id` and `type`.

**`vehicle_add`**
| # | Field | Type | Notes |
|---|---|---|---|
| 1 | **`year`** | int | |
| 2 | **`make`** | str | |
| 3 | **`model`** | str | |
| 4 | **`vin`** | str | 17 chars, no I/O/Q |
| 5 | **`effective_date`** | date | |
| 6 | `coverage_requested` | enum | `liability_only`, `full`, `same_as_existing` |
| 7 | `lienholder` | str \| null | Financed or leased |
| 8 | `primary_driver` | str | |
| 9 | `usage` | enum | `commute`, `pleasure`, `business` |
| 10 | `garaging_address` | Address | If different from mailing |

**`vehicle_remove`**
| # | Field | Type | Notes |
|---|---|---|---|
| 1 | **`vehicle_ref`** | str | VIN, or year/make/model description |
| 2 | **`effective_date`** | date | Often in the past |
| 3 | `reason` | enum | `sold`, `totaled`, `traded_in`, `other` |

**`proof_of_insurance`**
| # | Field | Type | Notes |
|---|---|---|---|
| 1 | **`document_type`** | enum | `id_card`, `dec_page`, `eoi` |
| 2 | **`recipient_name`** | str | Can be the insured themself |
| 3 | **`recipient_contact`** | str | Email or mailing address |
| 4 | `loan_number` | str | For EOI to a lender; don't confuse with policy number |
| 5 | `deadline` | date | |
| 6 | `additional_insured_requested` | bool | True → escalate (coverage change, not paperwork) |

**`address_change`**
| # | Field | Type | Notes |
|---|---|---|---|
| 1 | **`new_address`** | Address | |
| 2 | **`address_type`** | enum | `mailing`, `garaging`, `residence` |
| 3 | `move_date` | date | |

**`cancellation`**
| # | Field | Type | Notes |
|---|---|---|---|
| 1 | **`initiated_by`** | enum | `insured_request`, `nonrenewal_inquiry` |
| 2 | **`requested_cancel_date`** | date | Required if `insured_request` |
| 3 | `reason` | enum | `switched_carrier`, `sold_vehicle`, `moved`, `cost`, `other` |
| 4 | `refund_method` | enum | `check`, `original_payment`, `unspecified` |

**`billing`**
| # | Field | Type | Notes |
|---|---|---|---|
| 1 | **`billing_issue`** | enum | `premium_change_inquiry`, `payment_failed`, `refund_status`, `change_payment_plan`, `autopay` |
| 2 | `amount_referenced` | float | |
| 3 | `due_date` | date | |
| 4 | `invoice_number` | str | |

**`claim_status`**
| # | Field | Type | Notes |
|---|---|---|---|
| 1 | **`is_new_loss`** | bool | True → this is a first notice of loss, not a status check |
| 2 | **`claim_number`** | str | Required unless `is_new_loss` |
| 3 | `date_of_loss` | date | |
| 4 | `loss_type` | enum | `collision`, `theft`, `water`, `hail`, `fire`, `other` |
| 5 | `claimant_role` | enum | `insured`, `third_party` |
| 6 | `ask` | enum | `status`, `payment_timing`, `rental_car`, `submit_documents` |

### 4. Agent output: the work ticket

From the LLM (stages 1–2), in this order:

| # | Field | Type | Notes |
|---|---|---|---|
| 1 | `email_id` | str | |
| 2 | `policy_number` | str \| null | Normalized |
| 3 | `inferred_line_of_business` | enum \| null | From content; cross-checked against lookup |
| 4 | `sender_role` | enum | |
| 5 | `flags[]` | list | |
| 6 | `requests[]` | list | Each: `{type, source_span, fields, missing_fields}` |

Added by code (lookup + stage 3):

| # | Field | Type | Notes |
|---|---|---|---|
| 7 | `lookup_status` | enum | `found`, `not_found`, `lob_mismatch` |
| 8 | `action` | enum | Per request, see action set |
| 9 | `action_args` | obj | e.g. `{"fields": ["vin"]}` |
| 10 | `reasons[]` | list[str] | Which rules fired |
| 11 | `confidence` | float | Agreement across k=5 runs |
| 12 | `route` | enum | `auto`, `review`, `human`, set by confidence threshold + rules |

### 5. Action set (fixed)

| Action | Meaning |
|---|---|
| `process_endorsement` | Make the vehicle add/remove |
| `issue_document` | Send ID card, dec page, or EOI |
| `update_address` | Change mailing address |
| `rerate_and_update` | Change garaging address, re-price |
| `process_cancellation` | Cancel on the requested date |
| `reply_with_info` | Answer a billing or non-renewal question |
| `lookup_claim` | Pull claim status and reply |
| `route_to_fnol` | New loss → claims intake |
| `request_info` | Ask the customer for `action_args.fields` |
| `escalate` | Human required; `action_args.reason` says why |

---

## Rulebook (excerpt)

Rules run in order; the first match wins. Full rules: `src/rules.py`.

**Global**
- Any `flags[]` (attorney, DOI complaint, injury) → `escalate`
- `lookup_status != found` → `request_info(policy_number)`
- `sender_role == third_party` and request is not `claim_status` → `escalate(third_party)`
- Policy `status` is `cancelled` or `lapsed` → `escalate(inactive_policy)`

**By type**
- `vehicle_add`: missing required field → `request_info`. `usage == business` → `escalate`. Lienholder present and coverage resolves to `liability_only` → `request_info(coverage_confirmation)`. Otherwise `process_endorsement`.
- `vehicle_remove`: vehicle not on policy → `request_info(vehicle_ref)`. More than 30 days backdated → `escalate`. Otherwise `process_endorsement`.
- `proof_of_insurance`: `additional_insured_requested` → `escalate`. Otherwise `issue_document`.
- `address_change`: `mailing` → `update_address`. `garaging` → `rerate_and_update`. Homeowners `residence` → `escalate(new_risk)`.
- `cancellation`: open claim → `escalate`. Backdated → `escalate`. `nonrenewal_inquiry` → `reply_with_info`. Otherwise `process_cancellation`; notify the lienholder if there is one.
- `billing`: `payment_failed` → `reply_with_info` + `urgent_deadline`. Otherwise `reply_with_info`.
- `claim_status`: `is_new_loss` → `route_to_fnol`. Missing claim number → `request_info`. Otherwise `lookup_claim`.

---

## Evaluation

**Splits:** `calibration` (pick routing thresholds) and `test` (report numbers). The hand-written hard set is reported separately and never used for tuning.

**1. Accuracy:** deterministic comparison against the record, no LLM judge.
- Request detection: precision / recall over the set of `(type)` per email
- Request type: accuracy + confusion matrix
- Fields: accuracy per field after normalization (dates, VIN case, address parts)
- Missing-field handling: guessing a value when the record says it's absent counts as an error
- Action: exact match on `(action, action_args)`
- Errors attributed by stage: classify / lookup / extract / rules

**2. Confidence:** does confidence predict correctness?
- Per request: share of the 5 runs that agree on `(type, action, required fields)`. Per email: the minimum across its requests.
- Reliability plot + expected calibration error (ECE)
- **Tradeoff curve:** sort by confidence, plot share auto-handled vs. accuracy on that share
- All per-type numbers reported with 95% bootstrap intervals and sample sizes

**3. Slices:** accuracy by `noise[]` tag, by number of requests per email, and generated vs. hand-written.

**Optional comparison:** a single LLM call that picks the action end to end vs. the staged pipeline, on the same test set.

---

## Repo layout

```
data/
  policies.jsonl
  records.jsonl
  emails.jsonl
  handwritten/
src/
  schema.py            # Pydantic models for everything above
  generate_policies.py
  generate_records.py
  write_emails.py      # LLM writes emails from records
  validate_emails.py   # field-presence check, regenerate failures
  lookup.py
  rules.py
  agent/
    classify.py        # stage 1
    extract.py         # stage 2
    run.py             # full pipeline, k runs
  eval/
    score.py
    confidence.py
    report.py          # tables, plots, failure gallery
tests/
  golden/              # small fixed set of emails + expected tickets
  test_rules.py        # rulebook unit tests, no LLM
  test_golden.py       # pipeline vs. golden set, fails below threshold
memo/
  MEMO.md
reports/
.github/workflows/eval.yml
```

---

## Running it

```bash
pip install -r requirements.txt
export LLM_API_KEY=...          # cheap model; spend capped in config.yaml

python -m src.generate_policies --n 300
python -m src.generate_records --n 600
python -m src.write_emails
python -m src.validate_emails
python -m src.agent.run --split test --k 5
python -m src.eval.report
```

## CI

`.github/workflows/eval.yml` runs on every push:
- `test_rules.py`: rulebook unit tests (no API calls)
- `test_golden.py`: the pipeline on the golden set; fails if action accuracy drops below the threshold in `config.yaml`

---

## Failure gallery

Five real misses from the test-split run above (commit `1d20a8e`). Full detail in `reports/score_report_test_v1.json`.

**1. `E00012` — read as a plain cancellation, not a non-renewal**
> "I need to cancel my policy (ho0000108) since I'm not gonna renew it this year"

Extraction pulled `initiated_by=insured_request` and no cancel date, so the rulebook correctly asked for the missing date (`request_info`). But this is a non-renewal inquiry, which doesn't need a date and should have gone straight to `reply_with_info`. Stage 2 read "not gonna renew" as ordinary cancel language instead of catching the non-renewal pattern.

**2. `E00025` — a backdated cancellation extraction never saw**
> "I need to cancel my homeowner's insurance policy (HO-0000174)"

The record's cancel date is before the email even arrived, which should trigger `escalate(backdated)`. Extraction didn't pull a date out of the email at all, so the rulebook — acting correctly on what it was given — fell back to "missing required field." The date was in there; the model just missed it.

**3. `E00044` — every field right, routed wrong anyway**
> "Could you please send over the proof of insurance, specifically the ID card?"

Every extracted field was correct, including `additional_insured_requested=false`. It still got escalated. Stage 1 had flagged `urgent_deadline` on this lienholder email, and the global "any flag → escalate" rule fires ahead of the per-type rule. This is the same false-positive pattern `1d20a8e` was written to fix — one case slipped through.

**4. `E00046` — guessed instead of asking**
> "I thought I had it set to auto-pay, but I just noticed that my bank account didn't get charged this month... Can you check and let me know if there's an issue?"

The model decided this was an `autopay` issue and answered it directly. The record deliberately leaves `billing_issue` unset here, because the email genuinely doesn't say what's wrong — the right move was `request_info`, not a confident guess.

**5. `E00090` — a hallucination the system actually caught**
> "I wanted to reach out because I'm trying to get an update on my claim status for my policy PA-0000047"

The model invented a `claim_number` by reusing the policy number and routed it as a claim lookup. No claim number was ever given — the correct action was `request_info`. But the grounding check noticed `claim_number` wasn't actually in the email text and floored confidence to 0.0, so at the current threshold this never reaches `auto`. The one safety mechanism this project leans on worked, even though the raw action was wrong.

---

## What this doesn't show

- **Synthetic data.** The emails were written by an LLM from records I designed. Real customer email is messier and more varied, and these numbers would not transfer directly.
- **Planted difficulty.** I chose what makes an email hard. Real failure modes will include ones I didn't think of.
- **Generator bias.** The model that wrote the emails may phrase things in ways the agent model finds easy.
- **A simplified procedure.** The rulebook is a plausible sketch, not any insurer's actual procedures. Real procedures vary by carrier, state, and product.
- **No execution.** The agent produces tickets; it doesn't update a policy system or reply to anyone.
- **Small samples per type.** See the intervals in the report before trusting any single number.

