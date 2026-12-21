"""Work that tests/test_limited.py gives to child processes. Apart from the
tests, so that a child has nothing heavy to import before it starts."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path


def hold_the_lock(*_args: object, **_kwargs: object) -> None:
    """One C call that does not return, and keeps Python's lock."""
    re.match(r"(a+)+$", "a" * 64 + "b")


def grow() -> None:
    blocks = []
    for _ in range(100):  # 1 GB at most, should the limit not work
        blocks.append(b"x" * (10 << 20))
        time.sleep(0.01)
    time.sleep(60)


def die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def crash() -> None:
    raise ValueError("module exploded")


def leave_a_file_and_a_program(pid_file: str) -> None:
    """What a killed analysis leaves: the document on disk, tesseract running."""
    with tempfile.NamedTemporaryFile(delete=False) as document:
        document.write(b"%PDF")
    program = subprocess.Popen(["sleep", "60"])
    Path(pid_file).write_text(str(program.pid))
    time.sleep(60)
