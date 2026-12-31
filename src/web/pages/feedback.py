"""
The thumbs up or down under the results, and the comment (POST /r/<token>/feedback).
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from src.feedback import MAX_COMMENT_CHARS, FeedbackRecord, add_comment, save_feedback
from src.web.documents import FeedbackState, StoredDocument
from src.web.pages.results import _TOKEN_RE, _stored_document
from src.web.rendering import resolve_lang
from src.web.store import store

router = APIRouter()


def _feedback_state(document: StoredDocument, ticket: object) -> tuple[StoredDocument | FeedbackState, str | None]:
    """
    Where this visitor's vote is kept, and the ticket to send back.

    An uploaded document carries its own vote. The sample document is shared
    by every visitor, so each voter gets a small entry of their own in the
    store; its token is the ticket the browser returns with the next call.
    """
    if not document.demo:
        return document, None
    if isinstance(ticket, str) and _TOKEN_RE.match(ticket):
        state = store.get(ticket)
        if isinstance(state, FeedbackState):
            return state, ticket
    state = FeedbackState()
    return state, store.put(state)


@router.post("/r/{token}/feedback")
async def feedback(request: Request, token: str) -> JSONResponse:
    """
    Record a thumbs up/down, or the comment that follows a thumbs down.

    Body (JSON): `{"vote": "up" | "down"}` or `{"comment": "..."}`, plus the
    `ticket` of a previous answer when there was one. Stored by
    src/feedback.py: always a log line, plus a database row when configured.
    Never the document.
    """
    document = _stored_document(token)
    if document is None:
        return JSONResponse({"ok": False}, status_code=404)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"ok": False}, status_code=400)

    vote, comment = body.get("vote"), body.get("comment")
    if vote not in ("up", "down") and not isinstance(comment, str):
        return JSONResponse({"ok": False}, status_code=400)
    state, ticket = _feedback_state(document, body.get("ticket"))
    answer = {"ok": True} if ticket is None else {"ok": True, "ticket": ticket}

    if vote in ("up", "down"):
        result = document.result
        # One opinion = one row: a changed mind updates the stored vote.
        state.feedback_id = save_feedback(
            FeedbackRecord(
                rating=vote,
                band=result.band,
                score=None if result.band == "UNVERIFIABLE" else result.trust_score,
                document_type=result.document_type,
                flag_codes=[flag.code for flag in document.view.all_flags],
                lang=resolve_lang(request),
            ),
            feedback_id=state.feedback_id,
        )
        state.vote = vote
        return JSONResponse(answer)

    add_comment(state.feedback_id, comment[:MAX_COMMENT_CHARS])
    state.comment_sent = True
    return JSONResponse(answer)
