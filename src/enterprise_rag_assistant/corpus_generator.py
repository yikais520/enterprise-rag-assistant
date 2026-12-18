"""Reproducible generator for realistic, messy enterprise telecom documents.

Generates two corpus files in `data/raw/` designed with real-world RAG traps:
1. `q4_retention_policy_playbook.pdf` (multi-page PDF via ReportLab):
   - Running headers & footers on every page (naive extractors glue these mid-text)
   - Nested heading hierarchy (H1 -> H2 -> H3) with short policy exception clauses
   - Multi-page retention offer table spanning a page break (tests table continuity
     and header repetition when splitting large tables)
   - Shaded compliance callout boxes and table footnotes
   - A long unheaded narrative section with sharp topic shifts (tests where semantic
     chunking outperforms pure heading/recursive splitting)
2. `billing_escalation_sop.md` (realistic enterprise Markdown SOP):
   - Nested sections, Markdown tables, blockquote warnings, and code/SKU identifiers
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger(__name__)

DEFAULT_RAW_DIR = Path("data/raw")
PDF_FILENAME = "q4_retention_policy_playbook.pdf"
MARKDOWN_FILENAME = "billing_escalation_sop.md"

_HEADER_TEXT = "CONFIDENTIAL — CONSUMER RETENTION OPERATIONS | DOC-RET-2026-Q4"
_FOOTER_PREFIX = "Internal Policy Playbook — Do Not Distribute Externally"


def _draw_header_footer(canvas: Canvas, doc: SimpleDocTemplate) -> None:
    """Stamp running header and footer onto every PDF page."""
    canvas.saveState()
    width, height = letter

    # Running header (top margin)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(0.75 * inch, height - 0.45 * inch, _HEADER_TEXT)
    canvas.setStrokeColor(colors.HexColor("#CCCCCC"))
    canvas.line(
        0.75 * inch, height - 0.52 * inch, width - 0.75 * inch, height - 0.52 * inch
    )

    # Running footer (bottom margin)
    canvas.line(0.75 * inch, 0.62 * inch, width - 0.75 * inch, 0.62 * inch)
    canvas.drawString(0.75 * inch, 0.45 * inch, _FOOTER_PREFIX)
    canvas.drawRightString(width - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _build_pdf_styles() -> dict[str, ParagraphStyle]:
    """Create distinct font sizes so layout-aware parsers can detect heading levels."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "DocTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            textColor=colors.HexColor("#1B2A4A"),
            spaceAfter=10,
        ),
        "h1": ParagraphStyle(
            "Heading1Custom",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#1B2A4A"),
            spaceBefore=14,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "Heading2Custom",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=colors.HexColor("#2C4A7A"),
            spaceBefore=10,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            spaceAfter=6,
        ),
        "callout": ParagraphStyle(
            "CalloutCustom",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=13,
            textColor=colors.HexColor("#7A1C1C"),
            backColor=colors.HexColor("#FDF2F2"),
            borderColor=colors.HexColor("#C53030"),
            borderWidth=1,
            borderPadding=8,
            spaceBefore=6,
            spaceAfter=8,
        ),
        "footnote": ParagraphStyle(
            "FootnoteCustom",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=10.5,
            textColor=colors.HexColor("#4A5568"),
            spaceBefore=4,
            spaceAfter=4,
        ),
        "cell": ParagraphStyle(
            "TableCell",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
        ),
        "cell_header": ParagraphStyle(
            "TableHeader",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=colors.white,
        ),
    }


def _retention_matrix_rows() -> list[list[str]]:
    """Return an 18-row retention offer matrix designed to span a PDF page break."""
    return [
        [
            "Tier",
            "Churn Band",
            "Tenure Floor",
            "Max Credit",
            "Promo Code",
            "Approval Level",
        ],
        [
            "Platinum",
            "Critical (>=0.80)",
            "24 months",
            "$150",
            "RET-PLAT-150",
            "Director",
        ],
        [
            "Platinum",
            "High (0.60-0.79)",
            "18 months",
            "$100",
            "RET-PLAT-100",
            "Team Lead",
        ],
        [
            "Platinum",
            "Medium (0.40-0.59)",
            "12 months",
            "$60",
            "RET-PLAT-060",
            "Specialist",
        ],
        ["Platinum", "Low (<0.40)", "6 months", "$25", "RET-PLAT-025", "Auto-Approve"],
        ["Gold", "Critical (>=0.80)", "24 months", "$110", "RET-GOLD-110", "Manager"],
        ["Gold", "High (0.60-0.79)", "18 months", "$75", "RET-GOLD-075", "Team Lead"],
        [
            "Gold",
            "Medium (0.40-0.59)",
            "12 months",
            "$45",
            "RET-GOLD-045",
            "Specialist",
        ],
        ["Gold", "Low (<0.40)", "6 months", "$20", "RET-GOLD-020", "Auto-Approve"],
        ["Silver", "Critical (>=0.80)", "18 months", "$70", "RET-SILV-070", "Manager"],
        ["Silver", "High (0.60-0.79)", "12 months", "$50", "RET-SILV-050", "Team Lead"],
        [
            "Silver",
            "Medium (0.40-0.59)",
            "9 months",
            "$30",
            "RET-SILV-030",
            "Specialist",
        ],
        ["Silver", "Low (<0.40)", "6 months", "$15", "RET-SILV-015", "Auto-Approve"],
        [
            "Bronze",
            "Critical (>=0.80)",
            "12 months",
            "$40",
            "RET-BRNZ-040",
            "Team Lead",
        ],
        ["Bronze", "High (0.60-0.79)", "9 months", "$25", "RET-BRNZ-025", "Specialist"],
        [
            "Bronze",
            "Medium (0.40-0.59)",
            "6 months",
            "$15",
            "RET-BRNZ-015",
            "Auto-Approve",
        ],
        [
            "Prepaid",
            "Critical (>=0.80)",
            "12 months",
            "$20*",
            "RET-PREP-020",
            "Team Lead",
        ],
        [
            "Prepaid",
            "High (0.60-0.79)",
            "6 months",
            "$10*",
            "RET-PREP-010",
            "Auto-Approve",
        ],
        [
            "SMB-Flex",
            "Critical (>=0.80)",
            "24 months",
            "$200*",
            "RET-SMB-200",
            "VP Ops",
        ],
    ]


def generate_retention_playbook_pdf(output_path: Path) -> Path:
    """Generate the realistic multi-page Q4 Consumer Retention Policy Playbook PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _build_pdf_styles()

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.80 * inch,
        bottomMargin=0.80 * inch,
        title="Q4 Consumer Retention Policy Playbook",
        author="Consumer Retention Operations",
    )

    story: list[Any] = []

    # --- PAGE 1: Title, Section 1, Callout ---
    story.append(
        Paragraph("Q4 Consumer Retention Policy Playbook (FY2026)", styles["title"])
    )
    story.append(
        Paragraph(
            "Effective Date: October 1, 2026 | Owner: Consumer Group Operations & Analytics | "
            "Applies to: Care, Retention Desk, and Proactive Churn Triage Pipelines.",
            styles["footnote"],
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("1. Program Governance and Eligibility Scope", styles["h1"]))
    story.append(
        Paragraph(
            "This playbook establishes binding operational guardrails for consumer postpaid, "
            "prepaid, and small-business flex subscriber retention offers during Q4 FY2026. "
            "All proactive outreach lists are sourced nightly from the Subscriber Churn "
            "Ingestion Service (scored_accounts table) and segmented by churn risk band, "
            "account tenure, and average revenue per user (ARPU). Frontline specialists and "
            "automated assistants must verify account standing before quoting any bill credit.",
            styles["body"],
        )
    )

    story.append(Paragraph("1.1 Core Eligibility Prerequisites", styles["h2"]))
    story.append(
        Paragraph(
            "To qualify for a standard retention bill credit, a subscriber account must have "
            "at least 6 consecutive months of active service, zero fraud flags in the last "
            "12 months, and a verified billing address on file. Accounts migrating from a "
            "legacy sprint-era rate plan retain their original activation date for tenure "
            "calculations, provided the billing account number (BAN) remained continuous.",
            styles["body"],
        )
    )

    story.append(Paragraph("1.2 Disqualifying Policy Exceptions", styles["h2"]))
    story.append(
        Paragraph(
            "Exception: Accounts that received any discretionary retention credit within the "
            "preceding 90 calendar days are strictly ineligible for an additional bill credit "
            "regardless of churn score. Furthermore, subscribers with an active Equipment "
            "Installment Plan (EIP) balance more than 45 days past due must resolve arrears "
            "through Financial Care before any promo code in Section 2 may be applied.",
            styles["body"],
        )
    )

    story.append(
        Paragraph(
            "COMPLIANCE WARNING (FCC & TCPA): Specialists must never enroll a subscriber "
            "into a recurring add-on or rate-plan lock without explicit recorded verbal "
            "consent. Unconsented plan modifications constitute billing cramming and trigger "
            "immediate escalation to Regulatory Compliance within 4 business hours.",
            styles["callout"],
        )
    )

    story.append(Paragraph("1.3 Regional Promo Freeze Overrides", styles["h2"]))
    story.append(
        Paragraph(
            "During the holiday peak window (November 15 through December 31), discretionary "
            "credits exceeding $100 in the West and South regions require secondary Director "
            "sign-off even when the standard matrix permits Manager approval. North and East "
            "regions continue operating under standard approval tiers unless the weekly "
            "regional credit budget utilization exceeds 92 percent.",
            styles["body"],
        )
    )

    # --- SECTION 2: Multi-page Offer Matrix Table (intentionally crosses page break) ---
    story.append(Paragraph("2. Retention Offer Matrix and Credit Caps", styles["h1"]))
    story.append(
        Paragraph(
            "Section 2 defines the maximum one-time bill credit and approved promo code by "
            "customer tier and churn risk band. Offers are non-stackable unless explicitly "
            "paired with a Verified Network Outage Credit under Section 3. Specialists must "
            "log the exact promo code in CRM case notes for downstream ROI attribution.",
            styles["body"],
        )
    )

    story.append(Paragraph("2.1 Q4 Master Bill Credit Matrix", styles["h2"]))
    raw_rows = _retention_matrix_rows()
    table_data: list[list[Paragraph]] = []
    for row_idx, row in enumerate(raw_rows):
        cell_style = styles["cell_header"] if row_idx == 0 else styles["cell"]
        table_data.append([Paragraph(cell, cell_style) for cell in row])

    offer_table = Table(
        table_data,
        colWidths=[
            0.85 * inch,
            1.35 * inch,
            0.95 * inch,
            0.85 * inch,
            1.25 * inch,
            1.25 * inch,
        ],
        repeatRows=1,
    )
    offer_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B2A4A")),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#F4F6FA")],
                ),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(offer_table)
    story.append(
        Paragraph(
            "*Footnote 1 (Prepaid): Prepaid retention credits apply as airtime refill vouchers "
            "expiring in 60 days and cannot be refunded as cash. "
            "*Footnote 2 (SMB-Flex): Credits above $150 require a signed 12-month line-count "
            "commitment covering at least 5 active voice lines.",
            styles["footnote"],
        )
    )

    story.append(Paragraph("2.2 Bundled Loyalty Device Trade-In Boost", styles["h2"]))
    story.append(
        Paragraph(
            "Platinum and Gold accounts in the Critical or High churn bands may substitute "
            "their one-time bill credit for a $200 Promotional Trade-In Boost when upgrading "
            "to an eligible 5G flagship handset. The trade-in device must power on, hold a "
            "charge, and exhibit zero liquid damage or cracked LCD glass. Promotional trade-in "
            "credits disburse across 24 monthly bill installments; early line cancellation "
            "forfeits all remaining unapplied installment credits.",
            styles["body"],
        )
    )

    # --- PAGE BREAK to Section 3: Long narrative with hidden topic shifts (Semantic test!) ---
    story.append(PageBreak())
    story.append(
        Paragraph(
            "3. Operational Scenarios and Unstructured Field Guidance", styles["h1"]
        )
    )
    story.append(
        Paragraph(
            "Note: The following field scenarios consolidate recent operational bulletins "
            "covering outage compensation, handset valuation disputes, port-out save desk "
            "workflows, and international roaming shock mitigation.",
            styles["footnote"],
        )
    )

    # Topic A: Network Outage Compensation (no subheading!)
    story.append(
        Paragraph(
            "When a confirmed macro-tower outage lasts longer than 4 consecutive hours in a "
            "subscriber's primary home ZIP code, specialists may issue a Proactive Service "
            "Interruption Credit equal to 2 days of prorated monthly recurring charges without "
            "consuming the customer's 90-day discretionary retention budget. Tower outage "
            "status must be verified in the Network Operations Portal using the incident ticket "
            "ID before credit issuance. Localized indoor signal complaints without an open "
            "tower incident do not qualify for outage credits and should instead be routed to "
            "Technical Care for Wi-Fi Calling provisioning or a signal booster assessment.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "If an outage affects more than 5,000 subscribers simultaneously, the Automated "
            "Outage Recovery Batch runs within 24 hours of service restoration and posts SMS "
            "confirmations directly to impacted lines. Specialists encountering callers from "
            "a mass-outage ZIP code should check the pending batch flag first to prevent "
            "duplicate credit postings that distort regional margin reporting.",
            styles["body"],
        )
    )

    # Topic B: Handset Trade-In Valuation Disputes (sharp topic shift, no subheading!)
    story.append(
        Paragraph(
            "Warehouse inspection discrepancies frequently trigger high-emotion churn calls "
            "when a subscriber's mailed-in handset is downgraded from Tier A to Damaged. "
            "Specialists must review the high-resolution warehouse intake photographs stored "
            "in the Reverse Logistics Portal before honoring any manual valuation adjustment. "
            "If the intake photos are blurry, missing IMEI verification, or show only minor "
            "cosmetic bezel scuffs rather than screen fractures, Team Leads are authorized to "
            "restore the original quoted promotional value up to $400 using code REV-LOG-ADJ.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "In cases where the IMEI received at the warehouse does not match the IMEI "
            "registered during checkout, the specialist must verify whether the customer "
            "completed a warranty replacement through Assurant prior to shipping. Validated "
            "warranty swap IMEIs qualify for full promo reinstatement once the replacement "
            "claim number is attached to the billing adjustment record.",
            styles["body"],
        )
    )

    # Topic C: Port-Out Save Desk & Number Transfer PIN (another sharp topic shift!)
    story.append(
        Paragraph(
            "When a subscriber requests a Number Transfer PIN (NTP) through the self-service "
            "app or Care IVR, an automated high-priority save alert triggers for Platinum and "
            "Gold accounts with tenure exceeding 12 months. Federal number portability rules "
            "prohibit agents from delaying, blocking, or withholding a valid Transfer PIN once "
            "identity verification is complete. Agents may present a single concise retention "
            "offer from Section 2 during the call, but if the subscriber declines, the PIN "
            "must be released immediately and logged with disposition code PORT-RELEASED.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "For multi-line family plans initiating a port-out of 3 or more voice lines, "
            "specialists should calculate total household savings including Netflix or streaming "
            "perks before quoting a bill credit. Often a 12-month $15/line loyalty discount "
            "(code FAM-LOY-15) yields higher 6-month retention than a single lump-sum credit.",
            styles["body"],
        )
    )

    # Topic D: International Roaming Bill Shock
    story.append(
        Paragraph(
            "Subscribers returning from international travel occasionally incur unexpected "
            "pay-per-use maritime or cruise-ship roaming charges exceeding $300 in a single "
            "billing cycle. First-time roaming shock accounts may receive a one-time 50 percent "
            "courtesy rerate capped at $250 if the customer retroactively purchases a $50 "
            "International Data Pass for the travel window. Maritime satellite charges incurred "
            "after two automated SMS usage warnings were delivered are ineligible for full "
            "waiver without Manager approval.",
            styles["body"],
        )
    )

    # --- SECTION 4: Audit & Citation Requirements ---
    story.append(
        Paragraph("4. Audit Trail and AI Assistant Citation Rules", styles["h1"])
    )
    story.append(
        Paragraph(
            "Every retention decision recommended by an internal AI assistant or executed by "
            "a specialist must reference the exact policy document ID (DOC-RET-2026-Q4), "
            "page number, and section heading supporting the offer. Uncited credit approvals "
            "fail monthly QA audits and are excluded from specialist bonus attainment.",
            styles["body"],
        )
    )

    doc.build(story, onFirstPage=_draw_header_footer, onLaterPages=_draw_header_footer)
    logger.info("Generated PDF corpus at %s", output_path)
    return output_path


def generate_escalation_sop_markdown(output_path: Path) -> Path:
    """Generate a realistic messy enterprise Markdown SOP with tables and callouts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = """# Billing Escalation & Churn Triage SOP (SOP-OPS-412)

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
"""
    output_path.write_text(content.strip() + "\n", encoding="utf-8")
    logger.info("Generated Markdown corpus at %s", output_path)
    return output_path


def generate_all_corpus_files(output_dir: Path = DEFAULT_RAW_DIR) -> tuple[Path, Path]:
    """Generate both the realistic PDF playbook and Markdown SOP into output_dir."""
    pdf_path = generate_retention_playbook_pdf(output_dir / PDF_FILENAME)
    md_path = generate_escalation_sop_markdown(output_dir / MARKDOWN_FILENAME)
    return pdf_path, md_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    generate_all_corpus_files()
