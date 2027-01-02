"""
Comparison of two saved revisions of a PDF: which values were replaced.

Signal 4 of the overlay module, which calls it (this module must not import
overlay back). The other signals have a file each, next to this package.

One file per step: row_values.py reads a row, row_changes.py compares two of
them, row_pairs.py says which ones to compare. This one compares the pages.
"""
import logging
import re
from collections import Counter

import fitz

from src.models import Flag
from src.modules.content import fold_accents
from src.modules.overlay.revision_diff.row_changes import _row_changes, _values_of_moved_row
from src.modules.overlay.revision_diff.row_pairs import (
    MIN_STABLE_ROWS, _moved_in, _redone_rows, _rows_by_height, _rows_by_order, _same_layout,
)
from src.modules.overlay.revision_diff.row_values import _is_value_change, _split_values
from src.modules.shared.page_rows import visual_rows
from src.modules.shared.pdf_objects import find_eof_positions
from src.modules.shared.span_conflict import boxes_disjoint, is_interactive_editor, money_value
from src.modules.shared.values import value_spans

logger = logging.getLogger(__name__)

# Signals 1-3 only ever see the FINAL document. If a forger DELETES the
# original value outright (e.g. via a real redaction that strips the
# underlying text) instead of merely painting a box over it, there is no
# ghost text left underneath and no covering box to find — Signals 1-3 are
# structurally blind to this variant. PDF incremental saves make a rollback
# possible: each "%%EOF" marker delimits a complete, independently-openable
# prior version of the file (raw_bytes[:eof] IS that version), so we can
# reopen the version that existed BEFORE the edit and diff its extracted
# words, position-by-position, against the version AFTER.
#
# HARD vs SOFT mirrors Task 4's C2 gate exactly (see `_corroboration` in corroboration.py):
# only an interactive-editor Producer/Creator on the revision that made the
# change may escalate to a `_CONFIRMED` HARD code. The same document resaved
# by the SAME non-editor tool (e.g. a report engine correcting a value across
# sessions) must stay SOFT — never a fraud accusation for honest, ambiguous
# multi-session edits.


def _revision_value_flag(old_text: str, new_text: str, page_num: int, confirmed: bool,
                         nw: tuple) -> Flag:
    """Build the Signal-4 flag, with a money delta when both sides parse as amounts.

    `confirmed` picks the code exactly like `_cover_and_retype_flag`: the HARD
    `OVERLAY_REVISION_VALUE_CHANGED_CONFIRMED` iff the revision that changed
    the value was saved by an interactive editor (C2), else the SOFT
    `OVERLAY_REVISION_VALUE_CHANGED`.

    `nw` starts with the bbox (x0, y0, x1, y1) of where the changed value now
    sits, for preview highlighting: a bare 4-tuple (what `_diff_revision_page`
    passes) or a full `get_text("words")` tuple — only `nw[:4]` is read.
    """
    old_v, new_v = money_value(old_text), money_value(new_text)
    # money_value() reads the DAY of a date as an amount ("14/03/1992" -> 19.0),
    # which turned a birth-year change into "a change of +0.00". A date has no
    # money delta, so we skip it there. Nor has an account number.
    if any(kind != "<amount>" for text in (old_text, new_text) for *_, kind in value_spans(text)):
        old_v = new_v = None
    details = {"page": page_num, "old_value": old_text.strip(), "new_value": new_text.strip(),
              "bbox": tuple(nw[:4])}
    if old_v is not None and new_v is not None:
        delta = new_v - old_v
        details["delta"] = delta
        change_clause = f" (a change of {delta:+,.2f})"
    else:
        change_clause = ""

    base_msg = (f"A value differs between two saved revisions of this PDF on "
                f"page {page_num + 1}: \"{old_text.strip()}\" in the earlier "
                f"revision became \"{new_text.strip()}\" in the later "
                f"one{change_clause}. The earlier value was only recoverable "
                f"by rolling back to a prior incremental revision.")

    if confirmed:
        code = "OVERLAY_REVISION_VALUE_CHANGED_CONFIRMED"
        msg = (base_msg + " The revision that changed it was saved by an "
               "interactive editing tool, corroborating that this was a "
               "manual edit rather than template generation.")
    else:
        code = "OVERLAY_REVISION_VALUE_CHANGED"
        msg = base_msg

    return Flag(severity="critical", code=code, message=msg, details=details)


def _revision_text_flag(changes: list[dict], page_num: int) -> Flag:
    """One SOFT flag for all non-value text rewritten on a page between revisions.

    Names and addresses are not numbers, but changing the client's name on an
    invoice is exactly the edit a forger makes (real case: invoice_FRW, the
    payer's name and address replaced). We emit ONE flag per page, however
    many rows changed: three rewritten address lines are one edit, not three
    pieces of evidence (the evidence ledger would otherwise stack them).

    Always SOFT and "high", never `_CONFIRMED`: the module escalates to HARD
    only for value changes with an interactive-editor corroborator; a text
    rewrite stays a REVIEW-level finding.

    Args:
        changes: [{"old": str, "new": str, "bbox": tuple}, ...] in page order.
        page_num: 0-based page index.
    """
    shown = "; ".join(f"\"{c['old']}\" -> \"{c['new'] or '(removed)'}\""
                      for c in changes[:3])
    more = f" (and {len(changes) - 3} more)" if len(changes) > 3 else ""
    msg = (f"Text differs between two saved revisions of this PDF on page "
           f"{page_num + 1}: {shown}{more}. The earlier text was only "
           f"recoverable by rolling back to a prior incremental revision.")
    # "instances" is the multi-region shape src/preview.py understands: one
    # highlighted box per rewritten row, not only the first.
    details = {
        "page": page_num,
        "old_value": changes[0]["old"],
        "new_value": changes[0]["new"],
        "instances": [{"page": page_num, "bbox": c["bbox"], "old": c["old"], "new": c["new"]}
                      for c in changes],
    }
    return Flag(severity="high", code="OVERLAY_REVISION_TEXT_CHANGED",
                message=msg, details=details)


# What the page says is left to pay, alone on its row and without accents: "Facture
# acquittee", "Deja regle", "Paid on 12/03/2026", "Statut : payee", "Solde : 0,00 EUR". Not "Paid
# holidays are included" nor "amounts paid are kept".
_STATUS_ROW = re.compile(
    r"\W*(?:(?:mention|statut|status|etat|note|nota) ?: ?)?"
    r"(?:(?:cette |this )?(?:facture|invoice|bill|quittance|loyer) )?"
    r"(?:(?:est|a ete|is|has been|deja|already|integralement|entierement|fully) )*"
    r"(?:(?P<word>acquittee?|reglee?|payee?|soldee?|annulee?|annulation|paid|settled|void|cancell?ed"
    r"|paiement recu|paiement effectue|payment received)(?: (?:in full|(?:le|on|par|by|en) .*))?"
    r"|(?P<due>solde|reste a payer|net a payer|balance|amount due)(?: (?:restant|du|due|a payer))*"
    r"[ :]*(?:eur|[€$£])? ?0(?:[.,]0+)? ?(?:eur|[€$£])?)\W*")


def _status(row: dict) -> str | None:
    """The word that says "paid" or "cancelled" on a row, or None.

    Example: "FACTURE ACQUITTÉE" -> "acquittee"; "Merci de votre confiance" -> None
    """
    found = _STATUS_ROW.fullmatch(_plain_row(row))
    return found and (found["word"] or found["due"])


def _plain_row(row: dict) -> str:
    """The text of a row in lower case, without accents, one space between words."""
    return " ".join(fold_accents(" ".join(word[4] for word in row["words"])).lower().split())


def _removed_status(old_rows: list[dict], new_rows: list[dict]) -> list[dict]:
    """The rows saying "paid" or "cancelled" that a revision took off the page.

    Nothing was put in their place, so no pair of rows shows it. The other rows
    must still be there (the page was not written again), and the word must be
    on the page less often than before: "Paid" that became "Paid on 12/03/2026",
    or that moved to another row, was not removed.

    Example:
        "FACTURE ACQUITTEE" gone, 14 other rows unchanged -> its row
    """
    left = Counter(_plain_row(row) for row in new_rows)
    gone = []
    for row in old_rows:
        if left[_plain_row(row)]:
            left[_plain_row(row)] -= 1
        else:
            gone.append(row)
    removed = [row for row in gone if _status(row)]
    if len(old_rows) - len(gone) < MIN_STABLE_ROWS or len(gone) - len(removed) > 2:
        return []
    before, after = (" ".join(map(_plain_row, rows)) for rows in (old_rows, new_rows))
    return [row for row in removed if after.count(_status(row)) < before.count(_status(row))]


def _diff_revision_page(old_page, new_page, page_num: int, confirmed: bool,
                        same_pages: bool = True) -> list[Flag]:
    """Diff one page between two revisions, row by row, and emit Signal-4 flags.

    Steps:
      1. Group both revisions' words into visual rows (visual_rows), each IBAN,
         date and amount as one word of its own (_split_values).
      2. Pair the rows by their order (_rows_by_order), for a revision that also
         moved the page or its last lines. Identical token lists -> a STABLE row.
      3. Reflow guard: if fewer than MIN_STABLE_ROWS / MIN_STABLE_FRACTION of
         the old rows are stable or had only their figures redone (_redone_rows),
         the page was re-laid-out, not edited — report nothing rather than guess.
      4. In each non-stable row, find the replaced/deleted words, without those
         that merely moved or were placeholders (_row_changes).
      5. Value changes (amount, date) -> one critical flag each
         (_revision_value_flag, HARD with C2). Everything else -> one SOFT
         OVERLAY_REVISION_TEXT_CHANGED for the page.
         In rows paired by their order, only the values count: an issuer that
         lays its page out again may also reword a label.
      6. Do 3-5 again with each row and the one at the same height
         (_rows_by_height), without the changes already reported, nor those whose
         new text comes from another old row where a value was replaced.

      7. A row saying "paid" that is gone is reported as well (_removed_status),
         unless the two revisions do not have the same pages (`same_pages`).

    Example (corpus `redact_retype_incr`): 14 rows, 13 stable, row
    "Total TTC : 1 200,00 EUR" -> "Total TTC : 4 200,00 EUR" yields
    OVERLAY_REVISION_VALUE_CHANGED "1 200,00" -> "4 200,00" (delta +3,000.00).
    """
    old_rows = [_split_values(r) for r in visual_rows(old_page.get_text("words"))]
    new_rows = [_split_values(r) for r in visual_rows(new_page.get_text("words"))]

    flags: list[Flag] = []
    text_changes: list[dict] = []
    reported: set[tuple[float, str]] = set()        # (height of the old row, old value)
    changed: set[float] = set()                     # height of each old row with a change
    used: list[tuple[float, float, tuple]] = []     # (old row, new row, box of a text it explains)
    for pair_rows in (_rows_by_order, _rows_by_height):
        stable, differing = pair_rows(old_rows, new_rows)
        redone = _redone_rows(differing) if pair_rows is _rows_by_height else 0
        if not _same_layout(stable, old_rows, redone):
            continue                      # reflowed page: a row diff would be noise
        for old_row, new_row in differing:
            changes = _row_changes(old_row, new_row, old_rows, new_rows)
            if pair_rows is _rows_by_order:
                changes = _values_of_moved_row(changes)
            changes = [c for c in changes if (old_row["cy"], c[0]) not in reported
                       and all(old_cy == old_row["cy"] or new_cy != new_row["cy"]
                               or boxes_disjoint(c[2], box) for old_cy, new_cy, box in used)]
            moved_in = _moved_in(old_row, new_row, old_rows, new_rows)
            changed.update(old_row["cy"] for _ in changes)
            for old_text, new_text, bbox, _ in changes:
                if _is_value_change(old_text, new_text) and not moved_in:
                    reported.add((old_row["cy"], old_text))
                    kept = (word[:4] for word, tok in zip(new_row["words"], new_row["toks"])
                            if tok in old_row["toks"])
                    used += [(old_row["cy"], new_row["cy"], box) for box in (bbox, *kept)]
                    flags.append(_revision_value_flag(
                        old_text, new_text, page_num, confirmed, bbox))
                else:
                    text_changes.append({"old": old_text, "new": new_text, "bbox": bbox})
    if same_pages:
        for old_row in _removed_status(old_rows, new_rows):
            if old_row["cy"] in changed:          # "PAID" -> "UNPAID", already said
                continue
            x0, y0, x1, y1 = zip(*(word[:4] for word in old_row["words"]))
            text = " ".join(" ".join(word[4] for word in old_row["words"]).split())
            text_changes.append({"old": text, "new": "", "bbox": (min(x0), min(y0), max(x1), max(y1))})
    if text_changes:
        flags.append(_revision_text_flag(text_changes, page_num))
    return flags


def _signal_revision_value_changed(pdf_data, raw_bytes: bytes | None) -> list[Flag]:
    """Signal 4 — roll back through incremental PDF revisions and diff values.

    Skips entirely (returns no flags) when the file has at most one %%EOF —
    no incremental revisions exist to roll back to, so full-save forgeries
    are left to Signals 1-3 (this is a bonus path, not a replacement).

    For each consecutive revision pair, both truncations are opened
    independently; a truncation that fails to open is skipped (self-
    correcting against a stray "%%EOF" that appears inside a content stream
    rather than at a real version boundary, per `find_eof_positions`'s
    documented behaviour).

    Never raises: any failure at any step yields no flag for that revision
    pair rather than an exception (CLAUDE.md "never crash on malformed PDFs").
    """
    flags: list[Flag] = []
    if raw_bytes is None:
        return flags

    try:
        positions = find_eof_positions(raw_bytes)
    except Exception as exc:
        logger.warning("overlay: revision-diff EOF scan failed for %s: %s",
                       getattr(pdf_data, "file_path", "?"), exc)
        return flags

    if len(positions) <= 1:
        return flags  # no incremental revisions -> nothing to roll back to

    for old_eof, new_eof in zip(positions, positions[1:]):
        old_doc = None
        new_doc = None
        try:
            try:
                old_doc = fitz.open(stream=raw_bytes[:old_eof], filetype="pdf")
            except Exception:
                continue  # not a real prior-version boundary — skip this pair
            try:
                new_doc = fitz.open(stream=raw_bytes[:new_eof], filetype="pdf")
            except Exception:
                continue

            old_meta, new_meta = old_doc.metadata or {}, new_doc.metadata or {}
            old_producer = f"{old_meta.get('producer') or ''} {old_meta.get('creator') or ''}".casefold()
            new_producer = f"{new_meta.get('producer') or ''} {new_meta.get('creator') or ''}".casefold()
            # C2 ONLY, exactly like `_analyze_page`'s escalation: a same-producer
            # (or non-editor) resave must never be reported as HARD.
            confirmed = (new_producer != old_producer) and is_interactive_editor(new_producer)

            for page_num in range(min(old_doc.page_count, new_doc.page_count)):
                try:
                    flags.extend(_diff_revision_page(
                        old_doc[page_num], new_doc[page_num], page_num, confirmed,
                        same_pages=old_doc.page_count == new_doc.page_count))
                except Exception as exc:
                    logger.warning("overlay: revision-diff page %d failed: %s", page_num, exc)
        except Exception as exc:
            logger.warning("overlay: revision-diff comparison failed for %s: %s",
                           getattr(pdf_data, "file_path", "?"), exc)
        finally:
            if old_doc is not None:
                try:
                    old_doc.close()
                except Exception:
                    pass
            if new_doc is not None:
                try:
                    new_doc.close()
                except Exception:
                    pass

    return flags
