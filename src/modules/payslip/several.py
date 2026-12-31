"""Where each payslip starts and ends, in a file that holds several of them.

People join the payslips of three months in one PDF for a landlord or a bank. Read as
one document, it has three gross pays and three nets: no label has a single value, and
nothing is checked.
"""
import re

from src.modules.payslip.gap import contribution_totals
from src.modules.payslip.labels import GROSS_LABELS, YEAR_TO_DATE_WORDS
from src.modules.payslip.reading import label_remainders, net_before_tax, with_decimal_comma
from src.modules.shared.page_rows import line_amounts, normalize

SUMMARY_TITLES = ("recap", "synthese")  # how the title starts


def _is_whole(rows: list[str]) -> bool:
    """Whether this page alone prints a gross pay, a total of the contributions and a net.

    A page under the title of a summary does not count: its totals may be of several months.

    Example:
        >>> _is_whole(["Salaire brut   3 100,00", "Net à payer avant impôt   2 400,00"])
        False
    """
    if any(normalize(row).startswith(SUMMARY_TITLES) for row in rows):
        return False
    gross = label_remainders(rows, GROSS_LABELS, exclude=YEAR_TO_DATE_WORDS)
    return bool(net_before_tax(rows) and contribution_totals(rows) and any(map(line_amounts, gross)))


def _labels(rows: list[str]) -> set[str]:
    """The rows that hold an amount, without their figures.

    Example:
        >>> _labels(["Net payé   2 217,14", "Janvier 2024"])
        {'net paye'}
    """
    return {" ".join(re.findall("[a-z]+", normalize(row))) for row in rows if line_amounts(row)}


def payslips_of(pages: list[list[str]]) -> tuple[list[list[int]], list[int]]:
    """The page numbers of each payslip, and the pages that belong to no payslip in particular.

    A second page, an appendix, a cover or a summary may hold what explains the figures
    of any payslip of the file: the caller must not accuse a payslip it explains.
    Neighbours with the same net, one with half the rows of the other or less, are one
    payslip and its summary. Otherwise they are two months of one pay, or two copies.

    Args:
        pages: The visual rows of each page.

    Returns:
        The payslips and the other pages; all the pages as one payslip when fewer
        than two are whole.

    Example:
        >>> def page(net): return ["Salaire brut   3 100,00", "Total cotisations salariales   700,00",
        ...                        f"Net à payer avant impôt   {net}"]
        >>> payslips_of([page("2 400,00"), page("2 400,00")])
        ([[0], [1]], [])
        >>> payslips_of([page("2 400,00"), page("2 900,00"), ["Vos congés"]])
        ([[0], [1]], [2])
    """
    pages = [with_decimal_comma(rows) for rows in pages]
    nets = [net_before_tax(rows) if _is_whole(rows) else None for rows in pages]
    payslips: list[list[int]] = []
    for i, net in enumerate(nets):
        if net is None:
            continue
        few, many = sorted(len(_labels(pages[j])) for j in (max(i - 1, 0), i))
        if i and net == nets[i - 1] and 2 * few <= many:
            payslips[-1].append(i)
        else:
            payslips.append([i])
    if len(payslips) < 2:
        return [list(range(len(pages)))], []
    return payslips, [i for i, net in enumerate(nets) if net is None]
