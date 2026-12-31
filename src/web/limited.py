"""
Run one piece of work on an upload in a process that can be stopped.

MuPDF reads a page, and Pillow a photo, in one C call, which nothing inside
Python can interrupt. So everything that opens an upload runs in a child
process, which is killed when it passes its time limit or MAX_MEMORY_BYTES.

The children come from a "fork server" (Python's multiprocessing): a process
that has imported the analyzer once and copies itself for each piece of work.
A copy takes milliseconds, a fresh Python about two seconds.

This stops slow documents. It is not a security sandbox.

Example:
    >>> run(page_count, 30, data)
    1
    >>> run(time.sleep, 1, 60)
    Traceback (most recent call last):
    src.web.limited.Stopped: over 1 s
"""

from __future__ import annotations

import multiprocessing
import os
import pickle
import signal
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from multiprocessing import forkserver
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

# One whole analysis. The longest real one measured took 25 s.
ANALYSIS_LIMIT_S = 60
# What comes around it: page count, results view, one preview page (< 1 s),
# and the scan of a photo (about 5 s at most, see DECODE_DEADLINE_S).
DISPLAY_LIMIT_S = 30
# Resident memory of one child. Real documents peak near 600 MB.
# shortcut: a `tesseract` started by the child is not counted; it only gets
# page images of capped size. Sum the process group if that changes.
MAX_MEMORY_BYTES = 1536 * 1024 * 1024
# Children alive at once, whoever asks: with the line above, 6 GB of the
# container's 8. The analysis slots (src/web/api/limits.py) use two of them at most.
MAX_CHILDREN = 4
# The answer (findings, text, one PNG) is loaded into the site's own memory.
MAX_ANSWER_BYTES = 64 * 1024 * 1024
POLL_S = 0.05

_children = threading.BoundedSemaphore(MAX_CHILDREN)
_context = multiprocessing.get_context("forkserver")
# "__main__" too, or every child would import the uvicorn command again.
_context.set_forkserver_preload(["__main__", "src.web.api", "src.web.documents", "src.modules.twod_doc.photo"])


class Stopped(Exception):
    """The work passed a limit, or its process died: there is no result."""


def warm_up() -> None:
    """Start the fork server now, so the first upload does not wait for it."""
    forkserver.ensure_running()


def run(work: Callable, limit_s: float, *args: Any, **kwargs: Any) -> Any:
    """
    Return ``work(*args, **kwargs)``, computed in a child process.

    Args:
        work: A module-level function (the child imports it by name).
        limit_s: Seconds before the child is killed.
        *args, **kwargs: Its arguments, sent through a pipe, never a file.

    Raises:
        Stopped: over the time or memory limit, or the child died.
        RuntimeError: `work` raised; the message is the child's traceback.
    """
    # Every temp file of the child goes in this folder, removed here: a killed
    # child cannot delete the visitor's document itself.
    with _children, tempfile.TemporaryDirectory(prefix="trustyfile-", ignore_cleanup_errors=True) as folder:
        receiver, sender = _context.Pipe(duplex=False)
        with receiver:
            with sender:  # closed here once the child has its copy: its death then reads as EOFError
                child = _context.Process(target=_child, args=(sender, folder, work, args, kwargs), daemon=True)
                child.start()
            try:
                _wait(receiver, child.pid, limit_s)
                done, answer = pickle.loads(receiver.recv_bytes(MAX_ANSWER_BYTES))
            except (EOFError, OSError) as exc:
                raise Stopped("the process died or its answer was too big") from exc
            finally:
                _kill(child)
    if not done:
        raise RuntimeError(answer)
    return answer


def _wait(receiver: Connection, pid: int, limit_s: float) -> None:
    """Return when the child answers or dies; raise Stopped over a limit."""
    deadline = time.monotonic() + limit_s
    while not receiver.poll(POLL_S):
        if time.monotonic() > deadline:
            raise Stopped(f"over {limit_s} s")
        if _resident_bytes(pid) > MAX_MEMORY_BYTES:
            raise Stopped(f"over {MAX_MEMORY_BYTES >> 20} MB")


def _resident_bytes(pid: int) -> int:
    """Memory a process really uses; 0 once it is gone, or without /proc (macOS)."""
    # Not setrlimit: it counts reserved memory, 1.4 GB for a 140 MB analysis,
    # and more on a machine with more cores.
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        return 0


def _kill(child: multiprocessing.process.BaseProcess) -> None:
    """End the child and what it started (tesseract): they share its group."""
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:  # gone already, or stopped before its setsid()
        child.kill()
    child.join()


def _child(sender: Connection, folder: str, work: Callable, args: tuple, kwargs: dict) -> None:
    """In the child: do the work, send back (True, result) or (False, traceback)."""
    os.setsid()
    tempfile.tempdir = folder
    try:
        answer = pickle.dumps((True, work(*args, **kwargs)))
    except Exception:
        answer = pickle.dumps((False, traceback.format_exc()))
    sender.send_bytes(answer)
