"""
Payslip consistency checks (module: payslip).

There is no public register of salaries, so a payslip cannot be checked
against an outside source. What CAN be checked is its internal arithmetic,
which French law fixes since the 2019 withholding-tax reform (prélèvement à
la source, "PAS"). A forger who edits the net pay to look richer rarely
redoes every dependent figure.

Seven checks, each run ONLY when every number it needs is read without
ambiguity (one value per label, on the label's own line). Anything unclear
is skipped, never guessed: a skipped check is silence, a wrong guess would be
a false positive on an honest applicant, the worst outcome for this tool.

  PAYSLIP_NET_MISMATCH        net paid  !=  net before tax - PAS amount
  PAYSLIP_PAS_RATE_MISMATCH   PAS amount  !=  PAS base x PAS rate
  PAYSLIP_TRANSFER_MISMATCH   bank transfer  !=  net paid
  PAYSLIP_PAID_BEFORE_PERIOD  payment date  <  first day of the pay period
  PAYSLIP_NET_EXCEEDS_GROSS   net before tax  >  gross pay
  PAYSLIP_GROSS_CONTRIB_MISMATCH  net before tax  !=  gross - contributions
  PAYSLIP_TAXABLE_EXCEEDS_CUMUL   taxable net of the month  >  of the year so far

The last three catch a forger who raises "net before tax" and "net paid" by the
same sum: the withholding tax still adds up, the top of the payslip does not.

Example (the identity behind PAYSLIP_NET_MISMATCH):
    Net à payer avant impôt sur le revenu   2 400,00
    Impôt sur le revenu prélevé à la source  168,00
    Net payé                                 2 232,00   <- 2 400,00 - 168,00: OK
    Net payé                                 2 832,00   <- flagged (+600 edited in)

A file may hold the payslips of several months: each is checked on its own (several.py).

SIRET checksums are not repeated here: the content module already checks
every SIRET on every document (CONTENT_INVALID_SIRET).

Only run on documents classified "payslip" (src/document_type.py), so an
invoice line that happens to say "net à payer" is never read as a payslip.
All checks are SOFT: a typo-level mismatch on a real payslip lands in REVIEW
("verify this"), never in a fraud band on its own. Never raises.
"""
import logging

from src.models import Flag, ModuleResult
from src.modules.shared.page_rows import normalize, visual_pages
from src.modules.payslip.checks import (
    check_gross, check_net, check_paid_before_period, check_pas_rate, check_taxable_cumul, check_transfer,
)
from src.modules.payslip.reading import read_pas_line, with_decimal_comma
from src.modules.payslip.several import is_figure_row, payslips_of

logger = logging.getLogger(__name__)


def _check(lines: list[str], text: str) -> tuple[list[Flag], bool]:
    """The findings of one payslip, and whether its withholding tax could be read."""
    lines = with_decimal_comma(lines)
    full_text_norm = normalize(text)
    pas = read_pas_line(lines)
    flags: list[Flag] = []
    for check in (lambda: check_net(lines, full_text_norm, pas),
                  lambda: check_pas_rate(pas),
                  lambda: check_transfer(lines, full_text_norm),
                  # A net mismatch already questions these nets: one wrong
                  # figure must not count twice.
                  lambda: None if any(f.code == "PAYSLIP_NET_MISMATCH" for f in flags)
                  else check_gross(lines, full_text_norm),
                  lambda: check_taxable_cumul(lines, full_text_norm),
                  lambda: check_paid_before_period(full_text_norm)):
        flag = check()
        if flag is not None:
            flags.append(flag)
    return flags, pas is not None


def _check_pages(pages: list[list[str]], texts: list[str], numbers: list[int],
                 others: list[int]) -> tuple[list[Flag], bool]:
    """`_check` on the pages of one payslip, with what the other pages may explain.

    Their own gross pay or net is left out: two values under one label would silence the check.
    """
    every = sorted(numbers + others)
    lines = [line for i in every for line in pages[i] if i in numbers or not is_figure_row(line)]
    return _check(lines, "\n".join(texts[i] for i in every))


def _question(flag: Flag) -> str:
    """What a finding asks: three codes ask whether the net is right, and only one of them is given."""
    return "net" if "_NET_" in flag.code or "_GROSS_" in flag.code else flag.code


def analyze_payslip(pdf_data) -> ModuleResult:
    """Run the payslip arithmetic and date checks.

    Score 100 with low confidence when nothing was checkable (silence, not
    suspicion), same convention as the arithmetic module. Never raises.
    """
    if not getattr(pdf_data, "extraction_ok", True):
        return ModuleResult(module="payslip", flags=[], score=100, confidence=0.5)

    texts = list(getattr(pdf_data, "text_by_page", []) or [])
    # Visual rows when the file can be read (table layouts), plain text
    # lines otherwise.
    pages = visual_pages(getattr(pdf_data, "file_path", ""), month_only=True)
    if not pages or not any(pages) or len(pages) != len(texts):
        pages = [[line for line in text.splitlines() if line.strip()] for text in texts]
    flags: list[Flag] = []
    confidence = 1.0
    checked_anything = False

    try:
        payslips, others = payslips_of(pages)
        for numbers in payslips:
            found, checked = _check_pages(pages, texts, numbers, [])
            checked_anything |= checked
            if found and others:
                # An appendix may explain the figures: only what it leaves unexplained counts.
                # The dates of a payslip are its own: another page only adds other dates.
                left = {_question(flag) for flag in _check_pages(pages, texts, numbers, others)[0]}
                found = [flag for flag in found
                         if flag.code == "PAYSLIP_PAID_BEFORE_PERIOD" or _question(flag) in left]
            for flag in found:
                if any(f.code == flag.code for f in flags):
                    continue    # the same finding in two months is one reason, not two
                if len(payslips) > 1:
                    flag.details["page"] = numbers[0] + 1
                flags.append(flag)
    except Exception as exc:
        logger.warning("payslip: checks failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)
        return ModuleResult(module="payslip", flags=[], score=100, confidence=0.3)

    if not checked_anything:
        confidence = 0.3

    score = 100
    for f in flags:
        score -= {"low": 5, "medium": 15, "high": 30, "critical": 50}.get(f.severity, 0)
    return ModuleResult(module="payslip", flags=flags, score=max(0, score),
                        confidence=confidence)
