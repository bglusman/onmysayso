import pytest

from librarian_infra.site import SiteError, find_site_file, load_site

SITE = """
    schema = 1
    site = "t"
    [hosts.a]
    transport = "local"
    [hosts.b]
    transport = "ssh"
    address = "192.0.2.10"
    user = "librarian"
    [components.one]
    host = "b"
    secrets_dir = "/srv/one"
    [components.one.config]
    "x.y" = 1
    [components.one.config.nested]
    z = "v"
    [components.two]
    host = "a"
    [components.two.config]
    peer = "@one.host"
    port = "@one.config.x.y"
"""


def test_loads_hosts_and_flattens_nested_config(write):
    s = load_site(write("s.toml", SITE))
    assert s.hosts["a"].address == "127.0.0.1" and s.hosts["b"].transport == "ssh"
    assert s.components["one"].config == {"x.y": 1, "nested.z": "v"}


def test_references_resolve_to_another_components_placement(write):
    s = load_site(write("s.toml", SITE))
    assert s.resolved_config("two") == {"peer": "192.0.2.10", "port": 1}


@pytest.mark.parametrize("old,new,needle", [
    ('transport = "local"\n    [hosts.b]', 'transport = "carrier-pigeon"\n    [hosts.b]', "transport"),
    ('host = "b"\n    secrets_dir', 'host = "nowhere"\n    secrets_dir', "nowhere"),
    ('address = "192.0.2.10"\n    user', 'user', "address"),                    # ssh needs an address
    ('site = "t"', 'site = "t"\n    bogus = 1', "bogus"),
    ('peer = "@one.host"', 'peer = "@ghost.host"', "ghost"),
    ('peer = "@one.host"', 'peer = "@two.config.peer"', "cycle"),
    ('secrets_dir = "/srv/one"', 'secrets_dir = "relative/dir"', "secrets_dir"),
])
def test_rejects_invalid_sites(write, old, new, needle):
    assert old in SITE
    with pytest.raises(SiteError, match=needle):
        load_site(write("s.toml", SITE.replace(old, new))).resolved_config("two")


def test_a_site_file_with_a_secret_looking_key_is_refused(write):
    with pytest.raises(SiteError, match="secret"):
        load_site(write("s.toml", SITE.replace('"x.y" = 1', '"api_key" = "abc"')))


def test_search_order(tmp_path, monkeypatch):
    explicit = tmp_path / "e.toml"
    explicit.write_text("")
    env_file = tmp_path / "env.toml"
    env_file.write_text("")
    cwd_file = tmp_path / "librarian.site.toml"
    cwd_file.write_text("")
    assert find_site_file(str(explicit), {"LIBRARIAN_SITE": str(env_file)}, tmp_path, tmp_path / "xdg") == explicit
    assert find_site_file(None, {"LIBRARIAN_SITE": str(env_file)}, tmp_path, tmp_path / "xdg") == env_file
    assert find_site_file(None, {}, tmp_path, tmp_path / "xdg") == cwd_file
    cwd_file.unlink()
    assert find_site_file(None, {}, tmp_path, tmp_path / "xdg") is None
    (tmp_path / "xdg" / "librarian").mkdir(parents=True)
    xdg_file = tmp_path / "xdg" / "librarian" / "site.toml"
    xdg_file.write_text("")
    assert find_site_file(None, {}, tmp_path, tmp_path / "xdg") == xdg_file


def test_a_reference_falls_back_to_the_manifest_default(write):
    s = load_site(write("s.toml", SITE.replace('"x.y" = 1', "unused = 1")))
    assert s.resolved_config("two", {"one": {"x.y": 7}})["port"] == 7
    with pytest.raises(SiteError, match="no config key"):
        s.resolved_config("two")


HOSTILE = [
    ('address = "192.0.2.10"', 'address = "-oProxyCommand=touch_x"', "address"),
    ('address = "192.0.2.10"', 'address = "host name"', "address"),
    ('address = "192.0.2.10"', 'address = "a;b"', "address"),
    ('user = "librarian"', 'user = "-oProxyCommand=x"', "user"),
    ('user = "librarian"', 'user = "Bad User"', "user"),
    ('secrets_dir = "/srv/one"', 'secrets_dir = "/srv/../etc"', "secrets_dir"),
    ('secrets_dir = "/srv/one"', 'secrets_dir = "/srv/on\\u0007e"', "secrets_dir"),
    ('"x.y" = 1', '"data_dir" = "relative/dir"', "data_dir"),
    ('"x.y" = 1', '"data_dir" = "/a/../b"', "data_dir"),
    ('"x.y" = 1', '"api_url" = "ftp://h/x"', "api_url"),
    ('"x.y" = 1', '"api_url" = "http://user:pw@h/x"', "api_url"),
    ('"x.y" = 1', '"api_url" = "http://[::1"', "api_url"),
    ('"x.y" = 1', '"api_url" = "http://-oProxyCommand=x/"', "api_url"),
    ('"x.y" = 1', '"note" = "a\\u0001b"', "note"),
]


@pytest.mark.parametrize("old,new,needle", HOSTILE)
def test_site_values_are_validated(write, old, new, needle):
    assert old in SITE
    with pytest.raises(SiteError, match=needle):
        load_site(write("s.toml", SITE.replace(old, new)))


def test_identity_file_is_a_validated_path(write):
    ok = SITE.replace('user = "librarian"', 'user = "librarian"\n    identity_file = "/home/me/.ssh/k"')
    assert load_site(write("s.toml", ok)).hosts["b"].identity_file == "/home/me/.ssh/k"
    with pytest.raises(SiteError, match="identity_file"):
        load_site(write("s2.toml", SITE.replace('user = "librarian"', 'user = "librarian"\n    identity_file = "../k"')))


LISTS = [
    ('"x.y" = 1', '"rooms" = ["ok", "a\\u0001b"]', "rooms"),
    ('"x.y" = 1', '"hosts_urls" = ["http://h/x", "ftp://h/x"]', "hosts_urls"),
    ('"x.y" = 1', '"base_urls" = ["http://user:pw@h/x"]', "base_urls"),
    ('"x.y" = 1', '"data_dirs" = ["/a/b", "/a/../b"]', "data_dirs"),
    ('"x.y" = 1', '"data_paths" = ["relative"]', "data_paths"),
]


@pytest.mark.parametrize("old,new,needle", LISTS)
def test_list_values_are_validated_like_scalars(write, old, new, needle):
    with pytest.raises(SiteError, match=needle):
        load_site(write("s.toml", SITE.replace(old, new)))


SECRETS = [
    ('"x.y" = 1', '"api_token" = "abc"', "secret file"),
    ('"x.y" = 1', '"db_keys" = ["abc"]', "secret file"),
    ('"x.y" = 1', '"license_key" = "abc"', "secret file"),
    ('"x.y" = 1', '"api_token" = 12345', "secret file"),                       # non-string under a secret-ish key
    ('"x.y" = 1', '"api_keys" = [1, 2]', "secret file"),
    ('"x.y" = 1', '"model" = "sk-live-abcdefghijkl"', "secret file"),
    ('"x.y" = 1', '"model" = "sk_' + 'live_abcdefghijkl"', "secret file"),   # built in pieces: not a key-shaped literal
    ('"x.y" = 1', '"names" = ["fine", "sk-live-abcdefghijkl"]', "secret file"),
    ('"x.y" = 1', '"note" = "Authorization: Bearer abcdef0123456789abcdef"', "secret file"),
    ('"x.y" = 1', '"note" = "OMLX_API_KEY=sk-live-abcdefghij"', "secret file"),
    ('"x.y" = 1', '"note" = "use api_token: hunter2 here"', "secret file"),
    ('"x.y" = 1', '"note" = "sk-live-abcdefghij "', "secret file"),            # trailing space: search, not fullmatch
    ('"x.y" = 1', '"note" = "ey' + 'JhbGciOiJIUzI1NiJ9.ey' + 'JzdWIiOiIxMjM0NTY3ODkw.SflKxwRJSMeKKF2QT4fwpMeJf36POk6y"', "secret file"),
    ('"x.y" = 1', '"base" = "http://h:80/v1?api_key=abc123"', "secret file"),
    ('"x.y" = 1', '"base" = "http://h:80/v1?a=b&token=abc"', "secret file"),
    ('"x.y" = 1', '"servers" = [{ api_token = "abc" }]', "secret file"),         # array of tables
    ('"x.y" = 1', '"servers" = [{ name = "a", note = "sk-live-abcdefghij" }]', "secret file"),
]


@pytest.mark.parametrize("old,new,needle", SECRETS)
def test_secret_looking_keys_and_values_are_refused_with_a_pointer_to_secret_files(write, old, new, needle):
    with pytest.raises(SiteError, match=needle):
        load_site(write("s.toml", SITE.replace(old, new)))


ORDINARY = [
    '"llm.model" = "Qwen3-Coder-30B-A3B-Instruct-4bit"',          # a long model name
    '"digest" = "' + "ab12" * 16 + '"',                            # a bare 64-hex digest
    '"wake.keyword" = "librarian"', '"wake_keywords" = ["a", "b"]', '"tokenizer" = "whisper"',
    '"auth" = "basic authentication"', '"mode" = "task-force"', '"api_key_env" = "LIVEKIT_API_KEY"',
    '"token_ttl_seconds" = 600', '"hint" = "asked: keyboard"', '"image" = "docker.io/x/y@sha256:' + "ab12" * 16 + '"',
    '"base" = "http://h:80/v1?lang=en&keyboard=us"', '"host" = "very-long-hostname-example.example-domain.invalid"',
]


@pytest.mark.parametrize("line", ORDINARY)
def test_ordinary_values_are_not_mistaken_for_secrets(write, line):
    assert load_site(write("s.toml", SITE.replace('"x.y" = 1', line))).components["one"].config
