"""Guards shared by the tools: workspace confinement and URL checks."""

from __future__ import annotations

import ipaddress
import socket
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


def check_public_url(url: str) -> None:
    """Allow only http(s) URLs whose host resolves to public addresses.

    This blocks localhost, private networks and cloud metadata endpoints.
    """
    if not isinstance(url, str) or len(url) > 2048:
        raise SafetyError("Invalid URL.")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise SafetyError("Only http and https URLs are allowed.")
    host = parsed.hostname
    if not host:
        raise SafetyError("The URL has no host.")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, ValueError):
        raise SafetyError("Could not resolve that host.") from None
    if not infos:
        raise SafetyError("Could not resolve that host.")
    for info in infos:
        if not _is_public_ip(info[4][0]):
            raise SafetyError("That address is not allowed (not a public host).")


def clip(text: str, limit: int) -> str:
    """Cut long text and say so, so the model knows it is incomplete."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated, {len(text) - limit} more characters]"
