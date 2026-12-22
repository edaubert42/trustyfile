"""The names of the private corpus documents stay out of the repository."""

from pathlib import Path

import pytest

from scripts import corpus_names
from scripts.corpus_names import find_leaks, lines_naming, main, private_names, sample_key

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


@pytest.fixture
def repository(tmp_path, monkeypatch):
    """A folder with private documents in samples/ and one tracked file, code.py.

    The answers of git are canned: the CI test image has no git command. The
    last test and the corpus-names CI job run the real one.
    """
    folder = tmp_path / "samples" / "legitimate"
    (folder / "web").mkdir(parents=True)
    (folder / "Bail Dupré 2024.pdf").write_bytes(b"private")
    (folder / "12345.pdf").write_bytes(b"private too")
    (folder / "web" / "public-reference.pdf").write_bytes(b"public")
    for generic in ("notice.pdf", ".DS_Store", "Thumbs.db"):
        (folder / generic).write_bytes(b"generic name")
    monkeypatch.chdir(tmp_path)
    answers = {"ls-files": "code.py\0", "rev-list": "0123456789ab\n", "show": "Fix 12345.pdf"}
    monkeypatch.setattr(corpus_names, "_git", lambda command, *args: answers[command])
    Path("code.py").write_text("x = 'notice.pdf .DS_Store Thumbs.db'\n", encoding="utf-8")
    return tmp_path


def test_only_private_documents_are_looked_for(repository):
    # "12345" alone is an ordinary number: only the full file name counts.
    assert private_names(Path("samples")) == {"bail dupré 2024.pdf", "bail dupré 2024", "12345.pdf"}


@pytest.mark.parametrize("line", [
    '"Bail Dupré 2024.pdf"',
    "see bail dupré 2024",              # another case, no extension
    "Bail Dupre\u0301 2024.pdf",        # accent stored apart, as macOS does
])
def test_a_name_is_found_however_it_is_written(repository, line):
    assert lines_naming(private_names(Path("samples")), f"first\n{line}\n") == [2]


def test_a_name_in_a_tracked_file_fails_without_showing_it(repository, capsys):
    Path("code.py").write_text("x = 1\ny = 'Bail Dupré 2024.pdf'\n", encoding="utf-8")
    assert main([]) == 1
    out = capsys.readouterr().out
    assert "code.py:2" in out
    assert "dupré" not in out.casefold()


def test_a_name_in_a_new_commit_message_or_the_pull_request_fails(repository, monkeypatch):
    monkeypatch.setenv("PR_TEXT", "Found on Bail Dupré 2024")
    leaks = find_leaks(private_names(Path("samples")), base="main")
    assert len(leaks) == 2
    assert leaks[0].startswith("message of commit") and "pull request" in leaks[1]


def test_a_clean_repository_passes_and_an_empty_corpus_does_not(repository, tmp_path):
    assert main([]) == 0
    assert main([str(tmp_path / "nothing")]) == 2


def test_the_key_follows_the_content_not_the_name(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"same")
    (tmp_path / "b.pdf").write_bytes(b"same")
    assert sample_key(tmp_path / "a.pdf") == sample_key(tmp_path / "b.pdf")
    assert len(sample_key(tmp_path / "a.pdf")) == corpus_names.KEY_LENGTH


@pytest.mark.skipif(not private_names(SAMPLES) or not (ROOT / ".git").exists(),
                    reason="no private corpus, or no git: the corpus-names CI job covers it")
def test_this_repository_names_no_private_document(monkeypatch):
    """Runs on the developer's machine, before anything is pushed."""
    monkeypatch.chdir(ROOT)
    assert find_leaks(private_names(SAMPLES)) == []
