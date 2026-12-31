"""
A company that was already closed when the document was made.
"""

from datetime import date

import fitz

from src.extractors.pdf_extractor import PDFData
from src.models import Flag
from src.modules.coherence.document_day import dates, document_days
from src.modules.coherence.sheet import Sheet, read_sheet
from src.modules.external.company_registry import CompanyInfo
from src.modules.shared.page_rows import normalize


def _document_day(pdf_data: PDFData) -> date | None:
    """The latest day the document may have been made. When it does not say it clearly, the latest date it prints.

    A document printed again keeps its first day: the other one is that of the copy.
    """
    try:
        with fitz.open(pdf_data.file_path) as doc:
            sheet = read_sheet(doc)
    except Exception:
        sheet = Sheet(tuple(normalize(text) for text in pdf_data.text_by_page))
    # Not said: the date read may be the one of an older document it speaks of
    if (days := document_days(sheet)) and days.said:
        return days.first if days.reprinted else days.last
    return max((day for row in sheet.rows for day, _, _ in dates(row)), default=None)


def _closed_company_flags(pdf_data: PDFData, company: CompanyInfo, label: str, number: str, **details) -> list[Flag]:
    """The finding on a company that was closed before the month of the document.

    Not to the day: the last pay slip or invoice of a company covers the month it closed in.
    A date nobody can read, in the registry or on the page, does not clear the document.
    """
    if company.status != "closed":
        return []
    made = _document_day(pdf_data)
    if made and company.closure_date and made.isoformat()[:7] <= company.closure_date[:7]:
        return []
    return [Flag(
        severity="high",
        code="EXTERNAL_COMPANY_CLOSED",
        message=f"Company with {label} {number} is closed/inactive",
        details={
            label.lower(): number,
            "company_name": company.name,
            "status": company.status,
            "closure_date": company.closure_date,
            **details,
        }
    )]
