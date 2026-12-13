import http.server
import shutil
import socket
import ssl
import subprocess
import threading

import pytest

from atlas.safety import SafetyError, parse_http_url, resolve_public
from atlas.tools import ToolError, web


# ---- a tiny local web server, so no real internet is needed -------------------


class Recorder(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        Recorder.seen.append((self.headers.get("Host"), self.path))
        if self.path == "/redirect-blocked":
            self.send_response(302)
            self.send_header("Location", "http://blocked.test/secret")
            self.end_headers()
        elif self.path == "/redirect-ok":
            self.send_response(302)
            self.send_header("Location", "http://b.test:%d/final" % self.server.server_port)
            self.end_headers()
        elif self.path == "/big":
            body = b"y" * 3_000_000
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass
        elif self.path == "/binary":
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(b"\x00\x01")
        else:
            body = b"hello from " + self.path.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def start_server(tls_cert=None):
    Recorder.seen = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Recorder)
    if tls_cert:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(tls_cert[0], tls_cert[1])
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def server():
    s = start_server()
    yield s
    s.shutdown()


def fake_dns(monkeypatch, mapping):
    """Pretend DNS: names map to addresses, or to a SafetyError like the real check would raise."""
    calls = []

    def resolver(host, port):
        calls.append(host)
        answer = mapping[host]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(web, "resolve_public", resolver)
    return calls


# ---- pinning ---------------------------------------------------------------------


def test_connects_to_the_checked_address_and_keeps_the_host_name(server, monkeypatch):
    port = server.server_port
    fake_dns(monkeypatch, {"example.test": ["127.0.0.1"]})
    assert web.fetch_url(f"http://example.test:{port}/page") == "hello from /page"
    assert Recorder.seen == [(f"example.test:{port}", "/page")]


def test_name_is_looked_up_once_per_hop(server, monkeypatch):
    port = server.server_port
    calls = fake_dns(monkeypatch, {"a.test": ["127.0.0.1"], "b.test": ["127.0.0.1"]})
    out = web.fetch_url(f"http://a.test:{port}/redirect-ok")
    assert out == "hello from /final"
    assert calls == ["a.test", "b.test"]


def test_redirect_to_a_blocked_host_is_refused(server, monkeypatch):
    port = server.server_port
    fake_dns(monkeypatch, {"a.test": ["127.0.0.1"], "blocked.test": SafetyError("That address is not allowed.")})
    with pytest.raises(SafetyError):
        web.fetch_url(f"http://a.test:{port}/redirect-blocked")


def test_proxy_settings_are_ignored(server, monkeypatch):
    port = server.server_port
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    fake_dns(monkeypatch, {"example.test": ["127.0.0.1"]})
    assert web.fetch_url(f"http://example.test:{port}/x") == "hello from /x"


def test_falls_back_to_the_next_address(server, monkeypatch):
    port = server.server_port
    # The server only listens on 127.0.0.1, so a connection to 127.0.0.2 is refused.
    fake_dns(monkeypatch, {"example.test": ["127.0.0.2", "127.0.0.1"]})
    assert web.fetch_url(f"http://example.test:{port}/ok") == "hello from /ok"


def test_big_pages_are_cut_short(server, monkeypatch):
    port = server.server_port
    fake_dns(monkeypatch, {"example.test": ["127.0.0.1"]})
    out = web.fetch_url(f"http://example.test:{port}/big")
    assert "truncated" in out and len(out) < web.MAX_CHARS + 100


def test_binary_content_is_refused(server, monkeypatch):
    port = server.server_port
    fake_dns(monkeypatch, {"example.test": ["127.0.0.1"]})
    with pytest.raises(ToolError):
        web.fetch_url(f"http://example.test:{port}/binary")


# ---- TLS: the certificate is checked against the real name, not the address ---------


def make_cert(tmp_path, name):
    cert, key = tmp_path / f"{name}.pem", tmp_path / f"{name}.key"
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
            "-keyout", str(key), "-out", str(cert), "-subj", f"/CN={name}",
            "-addext", f"subjectAltName=DNS:{name}",
        ],
        check=True,
        capture_output=True,
    )
    return str(cert), str(key)


@pytest.fixture
def tls_trust(monkeypatch):
    def use(cert):
        monkeypatch.setattr(web, "_VERIFY", ssl.create_default_context(cafile=cert))

    return use


needs_openssl = pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl is not installed")


@needs_openssl
def test_https_checks_the_certificate_against_the_host_name(tmp_path, monkeypatch, tls_trust):
    cert, key = make_cert(tmp_path, "example.test")
    s = start_server((cert, key))
    try:
        tls_trust(cert)
        fake_dns(monkeypatch, {"example.test": ["127.0.0.1"]})
        assert web.fetch_url(f"https://example.test:{s.server_port}/secure") == "hello from /secure"
        assert Recorder.seen[0][0] == f"example.test:{s.server_port}"
    finally:
        s.shutdown()


@needs_openssl
def test_https_rejects_a_certificate_for_another_name(tmp_path, monkeypatch, tls_trust):
    cert, key = make_cert(tmp_path, "other.test")
    s = start_server((cert, key))
    try:
        tls_trust(cert)
        fake_dns(monkeypatch, {"example.test": ["127.0.0.1"]})
        with pytest.raises(ToolError):
            web.fetch_url(f"https://example.test:{s.server_port}/secure")
        assert Recorder.seen == []
    finally:
        s.shutdown()


# ---- URL and DNS checks --------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    ["http://user:pass@example.com/", "http://user@example.com/", "http://example.com:99999/", "http://[::1/"],
)
def test_odd_urls_rejected(url):
    with pytest.raises(SafetyError):
        parse_http_url(url)


def test_url_is_split_correctly():
    t = parse_http_url("https://example.com/a/b?x=1#frag")
    assert (t.scheme, t.host, t.port, t.target) == ("https", "example.com", 443, "/a/b?x=1")
    assert parse_http_url("http://example.com").target == "/"
    assert parse_http_url("http://example.com:8080/").port == 8080


def fake_getaddrinfo(monkeypatch, addresses):
    def fn(host, port, proto=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in addresses]

    monkeypatch.setattr(socket, "getaddrinfo", fn)


def test_one_private_answer_blocks_the_whole_host(monkeypatch):
    fake_getaddrinfo(monkeypatch, ["93.184.216.34", "10.0.0.5"])
    with pytest.raises(SafetyError):
        resolve_public("mixed.test", 80)


def test_public_answers_are_returned_once_each(monkeypatch):
    fake_getaddrinfo(monkeypatch, ["93.184.216.34", "93.184.216.34", "8.8.8.8"])
    assert resolve_public("ok.test", 80) == ["93.184.216.34", "8.8.8.8"]


def test_empty_answer_is_refused(monkeypatch):
    fake_getaddrinfo(monkeypatch, [])
    with pytest.raises(SafetyError):
        resolve_public("none.test", 80)
