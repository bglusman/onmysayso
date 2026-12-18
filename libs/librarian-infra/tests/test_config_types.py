import pytest

from librarian_infra.config_types import interpolate, type_problem, UnresolvedError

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
