"""The sign-in e-mail: what is sent to Brevo, and what a refusal leaves in the log (src/web/mail.py)."""

from __future__ import annotations

import html
import logging
import re

import pytest
import requests

from src.web import mail

EMAIL = "camille@exemple.fr"
URL = "https://www.trustyfile.com/compte/lien?token=s3cret-token"


@pytest.fixture
def brevo(monkeypatch):
    """Brevo's answer, to be set by the test, and the calls it received."""
    calls = []

    class Brevo:
        status, body = 201, b'{"messageId": "<1@relay.example>"}'
        error: Exception | None = None

    def post(url, **kwargs):
        calls.append((url, kwargs))
        if Brevo.error:
            raise Brevo.error
        response = requests.Response()
        response.status_code, response._content = Brevo.status, Brevo.body
        return response

    monkeypatch.setenv(mail.MAIL_KEY_ENV, "xkeysib-test")
    monkeypatch.setattr(mail.requests, "post", post)
    Brevo.calls = calls
    return Brevo


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_the_link_goes_to_the_one_address(brevo, lang, caplog):
    caplog.set_level(logging.DEBUG)
    assert mail.send_sign_in_link(EMAIL, URL, lang)
    [(url, call)] = brevo.calls
    assert url == mail.BREVO_URL
    assert call["headers"]["api-key"] == "xkeysib-test"
    assert call["json"]["to"] == [{"email": EMAIL}]
    assert call["json"]["sender"]["email"].endswith("@mail.trustyfile.com"), "the domain Brevo signs for"
    assert call["json"]["replyTo"] == {"email": "contact@trustyfile.com"}
    assert call["json"]["subject"] == mail.COPY[lang]["subject"]
    assert call["timeout"], "a silent Brevo must not hold a thread for ever"
    assert caplog.text == ""


@pytest.mark.parametrize("lang", ["fr", "en"])
def test_the_link_is_on_the_button_and_written_out(brevo, lang):
    """The button carries the link; the page and the plain text version also spell it out, to copy."""
    assert mail.send_sign_in_link(EMAIL, URL, lang)
    sent, copy = brevo.calls[0][1]["json"], mail.COPY[lang]
    page, text = sent["htmlContent"], sent["textContent"]
    assert re.findall(r'<a href="([^"]*)"[^>]*>([^<]*)</a>', page) == [(URL, copy["link"])]
    assert f">{URL}</td>" in page
    assert URL in text.splitlines(), "alone on its line: nothing else ends up in the address"
    assert "<" not in text
    for promise in ("once", "ignore"):
        assert copy[promise] in page and copy[promise] in text
    # No tracking pixel: the only image is the logo, at the same address for everyone.
    assert re.findall(r'src="([^"]*)"', page) == ["https://www.trustyfile.com/favicon-192x192.png"]


def test_the_address_is_escaped_in_the_page_only(brevo):
    url = URL + '&next="><img src=x>'
    assert mail.send_sign_in_link(EMAIL, url, "fr")
    sent = brevo.calls[0][1]["json"]
    assert "<img src=x>" not in sent["htmlContent"]
    [href] = re.findall(r'href="([^"]*)"', sent["htmlContent"])
    assert html.unescape(href) == url
    assert url in sent["textContent"].splitlines()


@pytest.mark.parametrize(("status", "body", "logged"), [
    (401, b'{"code": "unauthorized", "message": "Key not found"}', "HTTP 401, code unauthorized"),
    (402, b'{"code": "account_under_validation", "message": "..."}', "HTTP 402, code account_under_validation"),
    (400, b'{"code": "DNS records not properly configured"}', "code DNS records not properly configured"),
    (400, f'{{"code": "{EMAIL} is blocked", "message": "{EMAIL}"}}'.encode(), "HTTP 400, code ?"),
    (502, b"<html>Bad gateway</html>", "HTTP 502, code ?"),
    (500, b'["unexpected"]', "HTTP 500, code ?"),
])
def test_a_refusal_is_logged_without_the_address(brevo, caplog, status, body, logged):
    caplog.set_level(logging.ERROR)  # the corpus tests switch logging off when imported
    brevo.status, brevo.body = status, body
    assert not mail.send_sign_in_link(EMAIL, URL, "fr")
    assert logged in caplog.text
    assert EMAIL not in caplog.text and "s3cret-token" not in caplog.text


def test_brevo_unreachable(brevo, caplog):
    caplog.set_level(logging.ERROR)  # the corpus tests switch logging off when imported
    brevo.error = requests.ConnectionError(f"failed for {EMAIL}")
    assert not mail.send_sign_in_link(EMAIL, URL, "fr")
    assert "ConnectionError" in caplog.text
    assert EMAIL not in caplog.text
