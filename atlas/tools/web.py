"""Fetch a web page as plain text, with protection against reaching internal networks."""

from __future__ import annotations

from html.parser import HTMLParser

import httpx

from ..safety import SafetyError, check_public_url, clip
from .base import Tool, ToolError

MAX_BYTES = 1_000_000
MAX_CHARS = 30_000
MAX_REDIRECTS = 5
TIMEOUT_SECONDS = 15
ALLOWED_TYPES = {"application/json", "application/xml", "application/xhtml+xml"}


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "template"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth and data.strip():
            self.parts.append(data.strip())


def _html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    return "\n".join(parser.parts)


def fetch_url(url: str) -> str:
    current = url
    headers = {"User-Agent": "atlas-agent/0.1"}
    try:
        with httpx.Client(timeout=TIMEOUT_SECONDS, follow_redirects=False, headers=headers) as client:
            # Redirects are followed by hand so every hop is checked.
            for _ in range(MAX_REDIRECTS + 1):
                check_public_url(current)
                with client.stream("GET", current) as resp:
                    if resp.has_redirect_location:
                        current = str(httpx.URL(current).join(resp.headers["location"]))
                        continue
                    resp.raise_for_status()
                    ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                    if not (ctype.startswith("text/") or ctype in ALLOWED_TYPES):
                        raise ToolError(f"Unsupported content type: {ctype or 'unknown'}.")
                    body = bytearray()
                    for chunk in resp.iter_bytes():
                        body.extend(chunk)
                        if len(body) > MAX_BYTES:
                            break
                    text = bytes(body[:MAX_BYTES]).decode(resp.encoding or "utf-8", errors="replace")
                    if ctype in ("text/html", "application/xhtml+xml"):
                        text = _html_to_text(text)
                    return clip(text, MAX_CHARS)
            raise ToolError("Too many redirects.")
    except SafetyError:
        raise
    except httpx.HTTPStatusError as exc:
        raise ToolError(f"The server answered with HTTP {exc.response.status_code}.") from None
    except httpx.HTTPError:
        raise ToolError("Could not fetch that URL.") from None


def make_web_tool() -> Tool:
    return Tool(
        "fetch_url",
        "Download a public web page (http or https) and return its text. Use it to read "
        "documentation, articles or APIs that return text or JSON. It cannot reach local "
        "or private addresses.",
        {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
        fetch_url,
                       )
