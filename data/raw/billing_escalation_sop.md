# Billing Escalation & Churn Triage SOP (SOP-OPS-412)

**Effective:** Q4 FY2026 | **Owner:** Consumer Billing Operations | **Audience:** Ops Analysts, Care Escalation Leads, AI Triage Assistants

## 1. Escalation Intake & SLA Tiers

Incoming billing disputes and proactive high-churn alerts are triaged into four severity
levels based on monthly ARPU impact, regulatory exposure, and churn risk score from the
`scored_accounts` warehouse table.

> **CRITICAL:** Any complaint mentioning FCC, State Attorney General, BBB formal filing,
> or unauthorized line activation (cramming) bypasses Tier 1/Tier 2 queues and routes
> directly to **SEV-1 Regulatory Escalations** within 2 business hours.

### 1.1 Escalation SLA Matrix

| Severity | Trigger Criteria | First Response SLA | Resolution Target | Escalation Queue | Max Auto-Credit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| SEV-1 | FCC / AG complaint, cramming allegation, or outage >12h | 2 hours | 24 hours | Regulatory Escalations | $250 (Director) |
| SEV-2 | Churn score >=0.80 AND ARPU >=$120, or trade-in dispute >$250 | 4 hours | 48 hours | Executive Retention Desk | $150 (Manager) |
| SEV-3 | Churn score 0.60-0.79, recurring billing error, or promo drop | 12 hours | 3 business days | Billing Specialists | $75 (Team Lead) |
| SEV-4 | General invoice inquiry, prorated change, or autopay setup | 24 hours | 5 business days | Standard Care | $25 (Auto) |

### 1.2 Promo Drop & Missing Bill Credit Verification

When a subscriber reports a missing promotional bill credit (such as `RET-GOLD-075` or
a 24-month handset trade-in installment), analysts must inspect three billing flags
before issuing a manual make-good credit:

- **Flag 1 (`PROMO_ENROLL_DT`):** Confirm enrollment occurred within the 30-day promotional window.
- **Flag 2 (`RATE_PLAN_ELIGIBLE`):** Verify the customer did not downgrade below `SOC-5G-UNL` after enrollment; downgrades automatically unenroll recurring trade-in credits.
- **Flag 3 (`CYCLE_LAG`):** Promotional credits take 1 to 2 full billing cycles to appear on the invoice; catch-up credits post automatically on Cycle 2.

## 2. CRM Reason Code Mapping

Every resolved escalation must be tagged with a canonical reason code so downstream
churn analytics models (`api-ingestion-service`) can measure save-rate lift accurately.

| Reason Code | Root Cause Category | Eligible Retention Action | Requires Manager Audit |
| :--- | :--- | :--- | :--- |
| `RC-PRICE-INC` | Rate plan or fee increase dissatisfaction | Section 2 Bill Credit or Loyalty Discount (`FAM-LOY-15`) | No (within cap) |
| `RC-NET-OUT` | Verified macro-tower outage >=4 hours | 2-day Prorated Outage Credit (stackable) | No |
| `RC-TRADE-VAL` | Warehouse handset condition downgrade | Photo audit + `REV-LOG-ADJ` up to $400 | Yes (if >$200) |
| `RC-ROAM-SHK` | International or maritime roaming bill shock | 50% courtesy rerate (cap $250) + Data Pass | Yes (if >$150) |
| `RC-BILL-ERR` | Duplicate charge or autopay misfire | Full fee reversal + $15 inconvenience credit | No |
| `RC-COMP-OFF` | Competitor buyout / port-out threat | Single Section 2 offer; never block Transfer PIN | Yes (Platinum) |

## 3. Quality Assurance, Calibration, and Data Hygiene

Weekly QA calibration sessions review a stratified sample of 5 percent of all closed
SEV-1 and SEV-2 tickets to verify policy adherence, citation accuracy, and margin
leakage. Auditors score each ticket across four binary rubrics: identity verification
completed, 90-day prior-credit lookback checked, exact promo code documented, and
mandatory compliance disclosures delivered verbatim. Teams scoring below 90 percent
calibration accuracy for two consecutive weeks enter a 14-day targeted coaching sprint
with mandatory pre-issuance Team Lead review on all credits above $50.

Separately, data hygiene checks run nightly against the `dead_letter_records` table
maintained by the upstream ingestion pipeline. Malformed subscriber payloads containing
unparseable ARPU values or missing region codes are quarantined before scoring so they
never trigger false-positive retention outreach. Analysts investigating missing accounts
in the daily triage dashboard should query the `/v1/dead-letters` endpoint with the
`X-Request-ID` from the nightly batch summary rather than manually editing warehouse rows.

Finally, quarterly model drift reviews compare predicted churn probabilities against
observed 60-day voluntary port-out rates across each customer tier. When calibration
error exceeds 4 percentage points in any region, Analytics retrains the scoring weights
and updates the risk band thresholds in Section 2 before the next fiscal quarter begins.
