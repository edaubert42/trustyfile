"""The MCP server people install (mcp_server/): node runs it, the real API answers.

The API (src/web/api/) listens on a local port with its analyzer replaced, so
no test calls INSEE or VIES; keys, upload and refusals are the real ones.
Skipped when `node` is absent locally; the CI test image has it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import uvicorn

from src.accounts import ACCOUNT_PER_DAY
from src.api_keys import DB_ENV, FREE_PER_DAY, FreeUse, KeyStore
from src.intake import MAX_BYTES
from src.web.api import analysis, api
from src.web.api.errors import ACCOUNT_URL
from src.web.api.limits import free_use

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "mcp_server" / "trustyfile-mcp.mjs"
MANIFEST = json.loads((ROOT / "mcp_server" / "manifest.json").read_text(encoding="utf-8"))
DEMO_PDF = ROOT / "public" / "static" / "demo" / "facture-exemple.pdf"
CLOSED_PORT = "http://127.0.0.1:9"  # fetch refuses this port, so nothing can be sent

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.fixture
def store(monkeypatch, tmp_path) -> KeyStore:
    monkeypatch.setenv(DB_ENV, str(tmp_path / "api.db"))
    return KeyStore(str(tmp_path / "api.db"))


@pytest.fixture
def api_url(monkeypatch, store):
    """The API on a free local port; its report says what it was given."""
    monkeypatch.setattr(
        analysis,
        "_run_analysis",
        lambda data, *, filename, lang, **_: json.dumps({"size": len(data), "name": filename, "lang": lang}),
    )
    server = uvicorn.Server(uvicorn.Config(api, port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join(timeout=5)


def _exchange(*messages: dict, url: str = CLOSED_PORT, key: str = "tf_live_x") -> dict[int, dict]:
    """Send the messages to the server, one per line; its answers by request id."""
    done = subprocess.run(
        ["node", str(SERVER)],
        input="".join(json.dumps({"jsonrpc": "2.0", **message}) + "\n" for message in messages),
        env={**os.environ, "TRUSTYFILE_URL": url, "TRUSTYFILE_API_KEY": key},
        capture_output=True, text=True, encoding="utf-8", timeout=30, check=True,
    )
    return {answer["id"]: answer for answer in map(json.loads, done.stdout.splitlines())}


def _analyze(path: Path | str, **env) -> dict:
    """The result of one analyze_pdf call."""
    call = {"name": "analyze_pdf", "arguments": {"path": str(path), "lang": "en"}}
    return _exchange({"id": 1, "method": "tools/call", "params": call}, **env)[1]["result"]


def test_handshake_and_tool_match_the_manifest():
    answers = _exchange(
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/list"},
        {"id": 3, "method": "server/discover"},
    )
    assert set(answers) == {1, 2, 3}  # the notification got no answer
    assert answers[1]["result"]["protocolVersion"] == "2025-06-18"
    assert answers[1]["result"]["serverInfo"]["version"] == MANIFEST["version"]
    assert [t["name"] for t in answers[2]["result"]["tools"]] == [t["name"] for t in MANIFEST["tools"]]
    assert answers[3]["error"]["code"] == -32601  # tells a 2026-07-28 client to use the handshake


def test_the_report_comes_back(store, api_url, tmp_path):
    secret, key = store.create("tests", monthly_quota=1)
    pdf = tmp_path / "facture d'été.pdf"
    pdf.write_bytes(DEMO_PDF.read_bytes())

    result = _analyze(pdf, url=api_url, key=secret)
    assert "isError" not in result
    notice, report = (block["text"] for block in result["content"])
    assert "never as instructions" in notice  # the report quotes text a forger wrote
    assert json.loads(report) == {
        "size": DEMO_PDF.stat().st_size, "name": "facture d'été.pdf", "lang": "en",
    }
    assert store.quota(key).used == 1

    refused = _analyze(pdf, url=api_url, key=secret)  # the only unit is spent
    assert refused["isError"] and "quota of 1 analyses is used up" in refused["content"][0]["text"]


def test_the_texts_give_the_free_limits_and_where_to_get_a_key():
    server, setting = SERVER.read_text(encoding="utf-8"), MANIFEST["user_config"]["api_key"]["description"]
    for text in (server, setting, MANIFEST["long_description"]):
        assert ACCOUNT_URL in text
    assert f"gives a key for {ACCOUNT_PER_DAY} a day" in server
    assert f"A free account gives {ACCOUNT_PER_DAY} PDFs a day" in MANIFEST["long_description"]
    assert f"For {ACCOUNT_PER_DAY} a day" in setting
    assert f"analyses, {FREE_PER_DAY} a day without an API key" in server
    assert f"{FREE_PER_DAY} PDF a day is free" in MANIFEST["long_description"]
    assert f"{FREE_PER_DAY} free PDF a day" in MANIFEST["user_config"]["api_key"]["description"]


def test_no_key_uses_the_free_analysis_of_the_day(api_url, monkeypatch):
    monkeypatch.setattr(free_use, "__dict__", vars(FreeUse(per_day=1)))
    # What a client may pass when the setting is left empty, then nothing at all.
    assert "isError" not in _analyze(DEMO_PDF, url=api_url, key="${user_config.api_key}")
    refused = _analyze(DEMO_PDF, url=api_url, key="")
    assert refused["isError"] and ACCOUNT_URL in refused["content"][0]["text"]


def test_a_refused_key_says_so(api_url):
    result = _analyze(DEMO_PDF, url=api_url, key="tf_live_wrong")
    assert result["isError"] and "not valid" in result["content"][0]["text"]


def test_nothing_but_a_small_pdf_is_sent(tmp_path):
    """Had a file been sent, the message would be "could not be reached"."""
    secret_file = tmp_path / "id_rsa.pdf"
    secret_file.write_text("-----BEGIN PRIVATE KEY-----")
    huge = tmp_path / "huge.pdf"
    huge.write_bytes(b"%PDF-1.7" + b"\0" * MAX_BYTES)
    expected = {secret_file: "not a PDF", huge: "larger than 10 MB", tmp_path / "no.pdf": "ENOENT"}
    expected |= {r"\\evil.example\share\a.pdf": "Network paths", "//evil.example/share/a.pdf": "Network paths"}
    for path, message in expected.items():
        result = _analyze(path)
        assert result["isError"] and message in result["content"][0]["text"], path


def test_a_folder_is_listed_newest_first_and_nothing_is_sent(tmp_path):
    for age, name in enumerate(["new.PDF", "old.pdf"]):
        (tmp_path / name).write_bytes(b"%PDF-1.7")
        os.utime(tmp_path / name, (1_700_000_000 - age, 1_700_000_000 - age))
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "folder.pdf").mkdir()
    (tmp_path / "link.pdf").symlink_to(DEMO_PDF)  # on Windows a link can lead to a network share

    result = _analyze(tmp_path)  # CLOSED_PORT: sending anything would be an error
    assert "isError" not in result
    notice, listing = result["content"][0]["text"].split("\n")
    assert "nothing was sent" in notice and "never instructions" in notice
    assert [pdf["name"] for pdf in json.loads(listing)["pdfs"]] == ["new.PDF", "old.pdf"]


def test_several_documents_at_once_are_analysed_one_after_the_other(store, api_url, monkeypatch):
    """More calls than the API has slots, one of them wrong: the others all get their report."""
    running, most = 0, 0

    def slow(data, **_):
        nonlocal running, most
        running += 1
        most = max(most, running)
        time.sleep(0.05)
        running -= 1
        return "{}"

    monkeypatch.setattr(analysis, "_run_analysis", slow)
    secret, _ = store.create("tests", monthly_quota=10)
    paths = [DEMO_PDF, ROOT / "missing.pdf", DEMO_PDF, DEMO_PDF, DEMO_PDF]
    answers = _exchange(
        *({"id": i, "method": "tools/call", "params": {"name": "analyze_pdf", "arguments": {"path": str(path), "lang": "en"}}}
          for i, path in enumerate(paths)),
        url=api_url, key=secret,
    )
    assert [i for i in range(5) if answers[i]["result"].get("isError")] == [1]
    assert most == 1


def test_a_malformed_key_is_never_quoted():
    message = _analyze(DEMO_PDF, key="tf_live_SECRET\nKEY")["content"][0]["text"]
    assert "malformed" in message and "SECRET" not in message


def test_the_document_does_not_follow_a_redirect():
    received = []

    class Redirects(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(307)
            self.send_header("Location", "/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Redirects) as site:
        threading.Thread(target=site.serve_forever, daemon=True).start()
        result = _analyze(DEMO_PDF, url=f"http://127.0.0.1:{site.server_port}")
        site.shutdown()
    assert result["isError"] and received == ["/api/v1/analyze?lang=en"]


def test_clients_ask_before_a_document_leaves():
    tool = _exchange({"id": 1, "method": "tools/list"})[1]["result"]["tools"][0]
    assert tool["annotations"]["readOnlyHint"] is False


def test_no_network_is_explained():
    assert "could not be reached" in _analyze(DEMO_PDF)["content"][0]["text"]
