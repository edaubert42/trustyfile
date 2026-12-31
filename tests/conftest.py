"""
Make a run without the sample corpus impossible to mistake for a full one.

The gates that check detection quality (forgeries stay SUSPICIOUS, no false
positive on legitimate documents) read samples/, which is gitignored because
it holds real documents. Without it those tests skip: a dozen "skipped" lines
under ~1900 passes, easy to read as "all green".

- Any run without the corpus ends with a warning saying what was not checked.
- TRUSTYFILE_REQUIRE_CORPUS=1 turns the missing corpus into an error before
  any test runs. Use it for the full local run that clears a PR for merge.
  Only the `corpus` job of CI, which has the corpus, sets it.
- TRUSTYFILE_SHARD=<index>/<count> keeps one part of the tests (0/3, 1/3, 2/3
  together are the whole suite): CI runs the corpus gates on several runners.

Work on an upload runs in this process during the tests, not in a child
(see `work_in_this_process`).
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import pytest

from src.api_keys import FreeUse
from src.web import limited
from src.web.api.limits import free_use

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
REQUIRE_ENV = "TRUSTYFILE_REQUIRE_CORPUS"
SHARD_ENV = "TRUSTYFILE_SHARD"


def corpus_present() -> bool:
    """True when samples/ holds at least one PDF (a symlink to it counts)."""
    if not SAMPLES_DIR.is_dir():
        return False
    first_pdf = next(SAMPLES_DIR.rglob("*.pdf"), None)
    return first_pdf is not None


def pytest_sessionstart(session: pytest.Session) -> None:
    """Stop at once when the corpus is required and missing."""
    if os.environ.get(REQUIRE_ENV) == "1" and not corpus_present():
        raise pytest.UsageError(
            f"{REQUIRE_ENV}=1 but {SAMPLES_DIR} has no PDF. In a worktree, link it first: "
            "ln -s <main checkout>/samples samples"
        )


def shard(items: list, spec: str) -> list:
    """One part of the tests: shard([a, b, c, d], "0/3") -> [a, d].

    Every count-th test, not a block: the slow corpus documents sit side by
    side, so this spreads them over the parts.
    """
    index, count = map(int, spec.split("/"))
    if not 0 <= index < count:
        raise pytest.UsageError(f"{SHARD_ENV}={spec}: the index goes from 0 to {count - 1}")
    return items[index::count]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Keep only this runner's part of the tests, when CI asks for one."""
    if spec := os.environ.get(SHARD_ENV):
        items[:] = shard(items, spec)


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """Last lines of a run without the corpus: say what was not checked."""
    if corpus_present():
        return
    terminalreporter.write_sep("!", "CORPUS ABSENT", red=True, bold=True)
    terminalreporter.write_line(
        "samples/ is missing: the detection-quality gates were SKIPPED "
        "(forgeries stay SUSPICIOUS, no false positive on legitimate documents).",
        red=True,
    )
    terminalreporter.write_line(
        f"Green here does not clear a detection change. Rerun with the corpus and {REQUIRE_ENV}=1.",
        red=True,
    )


@pytest.fixture(autouse=True)
def work_in_this_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Replace the child process of src/web/limited.py by a plain call.

    A child imports the code afresh, so it would not see what a test patches
    (no network, a crashing module). The answer is still pickled, as on its
    way back from a child. tests/test_limited.py uses the real children.
    """
    def run(work, limit_s, *args, **kwargs):
        return pickle.loads(pickle.dumps(work(*args, **kwargs)))

    monkeypatch.setattr(limited, "run", run)


@pytest.fixture(autouse=True)
def free_plan_unused(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Every test starts a new day, with more free analyses than it needs: the count
    is one object for the whole process. The limit itself: tests/test_daily_limit.py.
    """
    monkeypatch.setattr(free_use, "__dict__", vars(FreeUse(per_day=100)))
