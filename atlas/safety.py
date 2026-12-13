"""Guards shared by the tools: workspace confinement and URL checks."""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


class SafetyError(Exception):
    """Raised when a request breaks a safety rule. The message is safe to show the model."""


def resolve_in_workspace(workspace: Path, user_path: str) -> Path:
    """Resolve a path and make sure it stays inside the workspace.

    resolve() follows symlinks, so a link pointing outside is caught too.
    """
    if not isinstance(user_path, str) or not user_path.strip():
        raise SafetyError("A file path is required.")
    if "\x00" in user_path:
        raise SafetyError("Invalid path.")
    root = workspace.resolve()
    candidate = (root / user_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise SafetyError("That path is outside the workspace.")
    return candidate


def _is_public_ip(raw: str) -> bool:
    ip = ipaddress.ip_address(raw.split("%")[0])
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return ip.is_global


@dataclass(frozen=True)
class HttpTarget:
    scheme: str
    host: str
    port: int
    target: str  # path and query


def parse_http_url(url: str) -> HttpTarget:
    """Check the shape of a URL. No network access happens here."""
    if not isinstance(url, str) or len(url) > 2048:
        raise SafetyError("Invalid URL.")
    try:
        parsed = urlparse(url)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        raise SafetyError("Invalid URL.") from None
    if parsed.scheme not in ("http", "https"):
        raise SafetyError("Only http and https URLs are allowed.")
    if parsed.username or parsed.password:
        raise SafetyError("URLs with a username or password are not allowed.")
    if not host:
        raise SafetyError("The URL has no host.")
    target = parsed.path or "/"
    if parsed.query:
        target += "?" + parsed.query
    return HttpTarget(parsed.scheme, host, port or (443 if parsed.scheme == "https" else 80), target)


def resolve_public(host: str, port: int) -> list[str]:
    """Look up a host and return its addresses, but only if every one is public.

    Callers must connect to one of the returned addresses, not look the name up again.
    A second lookup could answer differently (DNS rebinding).
    """
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError, ValueError):
        raise SafetyError("Could not resolve that host.") from None
    addresses: list[str] = []
    for info in infos:
        raw = info[4][0]
        if not _is_public_ip(raw):
            raise SafetyError("That address is not allowed (not a public host).")
        ip = str(ipaddress.ip_address(raw.split("%")[0]))
        if ip not in addresses:
            addresses.append(ip)
    if not addresses:
        raise SafetyError("Could not resolve that host.")
    return addresses


def check_public_url(url: str) -> None:
    """Allow only http(s) URLs whose host resolves to public addresses."""
    target = parse_http_url(url)
    resolve_public(target.host, target.port)


def clip(text: str, limit: int) -> str:
    """Cut long text and say so, so the model knows it is incomplete."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated, {len(text) - limit} more characters]"
