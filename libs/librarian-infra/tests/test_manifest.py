import pytest

from librarian_infra.manifest import ManifestError, load_manifest, load_manifests

BASE = """
    schema = 2
    id = "x"
    version = "1.0.0"
    summary = "s"
"""


def test_loads_a_minimal_manifest(write):
    m = load_manifest(write("a/component.toml", BASE))
    assert (m.id, m.version, m.depends_on, m.checks) == ("x", "1.0.0", (), ())


def test_loads_checks_config_and_secrets(write, stt_manifest):
    m = load_manifest(stt_manifest)
    assert m.checks[0].kind == "tcp" and m.checks[0].severity == "fail" and m.checks[0].timeout_s == 3
    assert m.config[0].key == "port" and m.config[0].default == 10300 and not m.config[0].required


@pytest.mark.parametrize("extra,needle", [
    ('bogus = 1', "bogus"),
    ('[[health]]\nname="a"\nkind="telepathy"', "telepathy"),
    ('[[health]]\nname="a"\nkind="http"', "url"),                       # kind parameter missing
    ('[[health]]\nname="a"\nkind="tcp"\nport=1\ntypo=1', "typo"),        # unknown check key
    ('[[health]]\nname="a"\nkind="tcp"\nport=1\nseverity="bad"', "severity"),
    ('[[health]]\nname="a"\nkind="tcp"\nport=1\n[[health]]\nname="a"\nkind="tcp"\nport=2', "duplicate"),
    ('[[health]]\nname="a"\nkind="tcp"\nport=1\nrequires=["nope"]', "nope"),
    ('[[config]]\nkey="k"\ntype="spaghetti"', "spaghetti"),
    ('[[config]]\nkey="k"\ntype="enum"', "values"),
    ('[[secrets]]\nname="S"\nfile="../escape.env"', "file"),
    ('depends_on = ["x"]', "itself"),
    ('[[health]]\nname="a"\nkind="tcp"\nport=1\nrequires=["b"]\n[[health]]\nname="b"\nkind="tcp"\nport=2', "later"),   # forward requires
    ('[[health]]\nname="a"\nkind="tcp"\nport=1\nrequires=["config"]', "config"),                               # no [[config]]
    ('[[health]]\nname="a"\nkind="file"\npath="/x"\nmode_max="rw"', "mode_max"),
    ('[[health]]\nname="a"\nkind="file"\npath="/x"\nmode_max=600', "mode_max"),
    ('[[health]]\nname="a"\nkind="file"\npath="/x"\nmode_max="0900"', "mode_max"),
])
def test_rejects_invalid_manifests(write, extra, needle):
    with pytest.raises(ManifestError, match=needle):
        load_manifest(write("a/component.toml", BASE + "\n" + extra))


def test_rejects_other_schema_versions(write):
    with pytest.raises(ManifestError, match="schema"):
        load_manifest(write("a/component.toml", BASE.replace("schema = 2", "schema = 1")))


def test_rejects_an_id_that_is_not_a_slug(write):
    with pytest.raises(ManifestError, match="id"):
        load_manifest(write("a/component.toml", BASE.replace('"x"', '"Bad Id"')))


def test_registry_rejects_duplicate_ids_and_cycles(write):
    a = write("a/component.toml", BASE + 'depends_on = ["y"]\n')
    b = write("b/component.toml", BASE.replace('"x"', '"y"') + 'depends_on = ["x"]\n')
    with pytest.raises(ManifestError, match="cycle"):
        load_manifests([a, b])
    c = write("c/component.toml", BASE)
    d = write("d/component.toml", BASE)
    with pytest.raises(ManifestError, match="duplicate"):
        load_manifests([c, d])


def test_depends_on_a_component_with_no_manifest_is_allowed(write):
    # The doctor reports it; the registry only rejects what cannot be ordered.
    assert load_manifests([write("a/component.toml", BASE + 'depends_on = ["elsewhere"]\n')])["x"].depends_on == ("elsewhere",)


@pytest.mark.parametrize("step,needle", [
    ('kind="run"\nargv="make install"\ncheck=["c"]\nundo="none"\nleaves_behind="x"', "argv"),      # a shell string, not a list
    ('kind="run"\nargv=["a"]\ncheck=["c"]\nundo="none"', "leaves_behind"),                         # no undo and no note
    ('kind="run"\nargv=["a"]\ncheck=[]\nundo=["u"]', "check"),
    ('kind="run"\nargv=["a"]\ncheck=["c"]', "undo"),
    ('kind="run"\nargv=[["a"], "b"]\ncheck=["c"]\nundo="none"\nleaves_behind="x"', "argv"),   # a mixed list
    ('kind="tree"\ndest="/opt/x"', "commit"),
    ('kind="telepathy"', "telepathy"),
])
def test_bad_install_steps_are_refused(write, step, needle):
    with pytest.raises(ManifestError, match=needle):
        load_manifest(write("a/component.toml", BASE + f'\n[[install]]\nid="s"\n{step}\n'))


def test_a_good_run_step_and_a_prose_note_load(write):
    m = load_manifest(write("a/component.toml", BASE + '\n[[install]]\nid="s"\nkind="run"\nargv=["a","b"]\ncheck=["c"]\nundo="none"\nleaves_behind="packages"\n[[install]]\nid="note"\ndoc="prose"\n'))
    assert [s.id for s in m.install] == ["s"] and m.install[0].params["argv"] == ["a", "b"]
