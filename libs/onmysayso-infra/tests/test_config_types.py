import pytest

from onmysayso_infra.config_types import interpolate, type_problem, UnresolvedError

ZERO = "docker.io/x/y@sha256:" + "0" * 64
REAL = "docker.io/x/y@sha256:" + "ab" * 32


@pytest.mark.parametrize("typ,value,ok", [
    ("string", "x", True), ("string", 3, False), ("string", "", False),
    ("int", 3, True), ("int", True, False), ("int", "3", False),
    ("bool", False, True), ("bool", 0, False),
    ("ip", "192.0.2.1", True), ("ip", "not-an-ip", False), ("ip", "192.0.2.300", False),
    ("port", 80, True), ("port", 0, False), ("port", 70000, False), ("port", "80", False),
    ("url", "http://192.0.2.1:80/x", True), ("url", "ws://h:1", True), ("url", "ftp://h", False), ("url", "h", False),
    ("list", ["a"], True), ("list", [], False), ("list", "a", False), ("list", [1], False),
    ("path", "/srv/x", True), ("path", "", False),
    ("duration", 3, True), ("duration", -1, False),
    ("image-digest", REAL, True), ("image-digest", ZERO, False), ("image-digest", "img:latest", False),
    ("image-digest", "docker.io/x/y@sha256:" + "a" * 64, False),          # one repeated hex character is a placeholder
    ("image-digest", "docker.io/x/y@sha256:" + "f" * 64, False),
    ("image-digest", "docker.io/x/y@sha256:" + "1" * 64, False),
    ("image-digest", REAL + "\n", False),                                 # trailing text
    ("image-digest", REAL + " ", False),
    ("image-digest", "docker.io/x/y@sha256:" + "ab" * 31 + "a", False),    # 63 hex
    ("image-digest", "docker.io/x/y@sha256:" + "ab" * 32 + "a", False),    # 65 hex
    ("image-digest", "docker.io/x/y@sha256:" + "AB" * 32, False),          # uppercase
    ("image-digest", "@sha256:" + "ab" * 32, False),                       # no repository
    ("image-digest", "docker.io/x/y@sha256:" + "0123456789abcdef" * 4, True),  # a real digest may contain zeros
    ("url", "http://[::1", False), ("url", "http://[", False),
])
def test_type_problem(typ, value, ok):
    assert (type_problem(typ, (), value) is None) is ok


def test_enum_values():
    assert type_problem("enum", ("a", "b"), "a") is None
    assert "one of" in type_problem("enum", ("a", "b"), "c")


def test_problem_text_never_contains_the_value():
    assert "hunter2" not in (type_problem("port", (), "hunter2") or "")
    assert "hunter2" not in (type_problem("enum", ("a",), "hunter2") or "")


def test_interpolate():
    assert interpolate("http://${host}:${port}/", {"host": "h", "port": 80}) == "http://h:80/"
    assert interpolate("plain", {}) == "plain"
    with pytest.raises(UnresolvedError, match="port"):
        interpolate("${port}", {})




@pytest.mark.parametrize("typ,value,ok", [
    ("lan-ip", "192.0.2.10", True), ("lan-ip", "10.1.2.3", True), ("lan-ip", "127.0.0.1", False), ("lan-ip", "0.0.0.0", False),
    ("lan-ip", "169.254.1.1", False), ("lan-ip", "224.0.0.1", False), ("lan-ip", "::1", False), ("lan-ip", "not-an-ip", False), ("lan-ip", 5, False),
    ("git-sha", "a" * 40, True), ("git-sha", "A" * 40, False), ("git-sha", "a" * 39, False), ("git-sha", "a" * 41, False),
    ("git-sha", "main", False), ("git-sha", 7, False),
    ("env-name", "none", True), ("env-name", "MODEL_KEY", True), ("env-name", "_A_1", True), ("env-name", "A" * 64, True),
    ("env-name", "", False), ("env-name", "1ABC", False), ("env-name", "lower_key", False), ("env-name", "a1b2c3d4" * 4, False),
    ("env-name", "A" * 65, False), ("env-name", "A-B", False), ("env-name", "A B", False), ("env-name", "K=val", False),
    ("env-name", "sk-1234567890abcdef", False), ("env-name", "NONE_?bad", False), ("env-name", 7, False),
])
def test_lan_ip_and_git_sha_boundaries(typ, value, ok):
    assert (type_problem(typ, (), value) is None) is ok
    if not ok and isinstance(value, str) and value:
        assert value not in (type_problem(typ, (), value) or "")
