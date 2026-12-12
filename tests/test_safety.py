import os

import pytest

from atlas.safety import SafetyError, check_public_url, resolve_in_workspace


def test_path_inside_ok(tmp_path):
    assert resolve_in_workspace(tmp_path, "a/b.txt") == (tmp_path / "a" / "b.txt").resolve()


@pytest.mark.parametrize("bad", ["../x", "/etc/passwd", "a/../../x", "", "   ", "a\x00b"])
def test_path_escape_blocked(tmp_path, bad):
    with pytest.raises(SafetyError):
        resolve_in_workspace(tmp_path, bad)


def test_symlink_escape_blocked(tmp_path):
    outside = tmp_path.parent / "outside_dir"
    outside.mkdir(exist_ok=True)
    ws = tmp_path / "ws"
    ws.mkdir()
    os.symlink(outside, ws / "link")
    with pytest.raises(SafetyError):
        resolve_in_workspace(ws, "link/secret.txt")


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://localhost/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/",
        "http://192.168.1.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://2130706433/",
        "file:///etc/passwd",
        "ftp://example.com/",
        "http:///nohost",
    ],
)
def test_bad_urls_blocked(url):
    with pytest.raises(SafetyError):
        check_public_url(url)
