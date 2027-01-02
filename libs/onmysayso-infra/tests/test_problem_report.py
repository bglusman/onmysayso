"""``onmysayso report``: planted names, keys, addresses, paths and words in every place it reads, and none comes out
at a level that did not ask for it. Everything here is made up."""

import json
import socket
import stat

import pytest

from onmysayso_infra import cli, machine_info, problem_report, report_logs
from onmysayso_infra.ssh_transport import RunResult

# Joined at run time so that no scanner takes them for real keys.
KEY = "sk-" + "proj-PLANTEDKEY0123456789abcdef"
BEARER = "Bearer " + "PLANTEDBEARERabcdef123456"
LAN = "192.168.77.41"
HOSTED = "models.marmot-private.com"
LOCAL_HOST = "vaultbox.lan"
HOME = "/home/zorblat/quince-things"
MATRIX = "@zorblat:matrix.marmot-private.com"
PERSON, OTHER, ROOM, DEVICE, HOSTNAME = "Zorblat", "Quimby", "snugroom", "attic-puck-7", "mainbox9"
TYPED_NAME = "Yevgenia"          # said aloud, and no word of the configuration
PRIVATE = "purple walrus diagnosis"
OFF = "ochre badger secret"
SPOKEN = "feed the heron at noon"

HOUSE_WORDS = (PERSON, OTHER, ROOM, DEVICE, HOSTNAME)
NEVER = (KEY, "PLANTEDBEARER", LAN, HOSTED, LOCAL_HOST, "marmot-private", HOME, "quince-things", MATRIX, PRIVATE, OFF,
         "purple walrus", "ochre badger", "DIGEST" * 3)

SOURCE = '''
import logging
log = logging.getLogger(__name__)

class BrainError(Exception):
    pass

def reply():
    Tool("set_timer", "d", {}, None)
    log.warning("request log write failed for %s after %d tries: %s", 1, 2, 3)
    log.error("could not reach the speaker in %s", "x")
'''

MANIFEST = """
schema = 2
id = "core"
version = "1.0.0"
summary = "s"
[[config]]
key = "config_path"
type = "path"
[[health]]
name = "port"
title = "Core accepts connections"
kind = "tcp"
host = "127.0.0.1"
port = "PORT"
hint = "start it"
[[health]]
name = "household-file"
title = "Household file is there"
kind = "file"
path = "/nonexistent/zorblat/quince-things/household.json"
hint = "write it"
"""


def _closed_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _turn(mode="normal", heard=SPOKEN, **extra):
    return {"mode": mode, "private": mode != "normal", "outcome": "error", "via": "model", "heard": heard,
            "reply": heard, "tools": ["set_timer", f"{PERSON}__diary"], "input": "wake", "person": PERSON,
            "calls": [{"status": 503, "error": f"BrainError: {KEY} at {LAN}", "first_ms": 12.5, "total_ms": 40,
                       "url": f"https://{HOSTED}/v1", "model": f"{PERSON}-tune", "body": {"x": heard}}], **extra}


@pytest.fixture
def house(tmp_path):
    root = tmp_path / "root"
    module = root / "libs" / "x" / "src" / "pkg" / "mod.py"
    module.parent.mkdir(parents=True)
    module.write_text(SOURCE)
    (root / "deploy" / "core").mkdir(parents=True)
    (root / "deploy" / "core" / "component.toml").write_text(MANIFEST.replace("PORT", str(_closed_port())))

    state = tmp_path / "state"
    (state / "request-log").mkdir(parents=True)
    (state / "marked-moments").mkdir()
    records = [_turn(), _turn("private", PRIVATE), _turn("off_the_record", OFF),
               _turn(heard=PRIVATE, private=True)]   # "just for you": normal mode, private all the same
    (state / "request-log" / "requests-2027-01-01.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    spoken = f"{SPOKEN}, tell {TYPED_NAME}; my key is {KEY} and {BEARER} at {LAN} {HOSTED} {LOCAL_HOST} {HOME} {MATRIX}"
    moment = {"ts": "2027-01-01T00:00:00+00:00", "person": PERSON, "room": ROOM, "device_id": DEVICE,
              "satellite": "room_speaker", "note": "I said heron", "may_leave_house": True, "role": "adult", "turns": [
                  _turn(heard=spoken), _turn("private", PRIVATE), _turn("off_the_record", OFF)]}
    (state / "marked-moments" / "0123456789ab.json").write_text(json.dumps(moment))

    household = tmp_path / "household.json"
    household.write_text(json.dumps({
        "state_dir": str(state), "language": PERSON, "turn_deadline_s": 7,
        "llm": {"url": f"http://{LAN}:8080/v1", "model": f"{HOME}/{PERSON}-qwen3-8b.gguf", "api_key": KEY},
        "hosted": {"url": f"https://{HOSTED}/v1", "model": f"{OTHER}", "api_key_env": "X"},
        "devices": [{"device_id": DEVICE, "user": PERSON, "ceiling": "adult", "token_sha256": "DIGEST" * 3,
                     "attested_accounts": {MATRIX: {"person": OTHER}}}],
        "media": {"speakers": {ROOM: "media_player.snug"}, "default_room": ROOM},
        "ha": {"url": f"http://{LOCAL_HOST}:8123", "token": KEY},
        "people": {PERSON: {"style": f"{PRIVATE}", "words": [HOSTED]}}}))
    site = tmp_path / "site.toml"
    site.write_text(f'schema = 1\nsite = "{PERSON}-house"\n[hosts.{HOSTNAME}]\ntransport = "local"\n'
                    f'[components.core]\nhost = "{HOSTNAME}"\n[components.core.config]\nconfig_path = "{household}"\n')

    loose = f"{KEY} {BEARER} {LAN} {HOSTED} {HOME} {MATRIX} {PRIVATE}"
    log = tmp_path / "core.log"
    log.write_text("\n".join([
        f"2027-01-01 10:00:00,000 WARNING pkg.mod: request log write failed for {PERSON} after 3 tries: {loose}",
        f"ERROR pkg.mod: could not reach the speaker in {ROOM}",
        f"ERROR pkg.mod: could not reach the speaker in {ROOM} {OFF}",
        f"ERROR {PERSON}: {loose}",
        f"free text {OFF} {loose}",
        "Traceback (most recent call last):",
        f'  File "{HOME}/app/pkg/mod.py", line 9, in reply',
        f"    say('{PRIVATE}')",
        f'  File "{HOME}/{PERSON}.py", line 3, in {OTHER}',
        f"pkg.mod.BrainError: {loose}",
        'INFO web: core_turn ' + json.dumps({"outcome": "timeout", "ms": {"core_total": 5000, PERSON: 1},
                                             "route": {"tools": [f"{PERSON}__diary"]}}),
    ]) + "\n")
    check = tmp_path / "verify.txt"
    check.write_text(f"FAIL room: expected room {ROOM!r} got {loose}\nPASS accounts: {PERSON}\nSummary: 1/2 passed\n")
    return {"root": root, "site": site, "log": log, "check": check, "out": tmp_path / "report.md"}


@pytest.fixture(autouse=True)
def no_real_machine(monkeypatch):
    journal = json.dumps({"__REALTIME_TIMESTAMP": "1798797600000000",
                          "MESSAGE": f"ERROR pkg.mod: could not reach the speaker in {ROOM}\n{PRIVATE} {KEY} {LAN}"})

    def runner(argv, timeout, input=None):
        if argv[0] == "journalctl":
            return RunResult(0, journal + "\n")
        if "rev-parse" in argv:
            return RunResult(0, "a" * 40 + "\n")
        return RunResult(0, "")

    monkeypatch.setattr(cli, "RUNNER", runner)
    monkeypatch.setattr(machine_info, "hardware_info", lambda: {
        "chip": f"Intel of {PERSON} {LAN}", "arch": "x86_64", "ram_gb": 31.9, "gpu": "NVIDIA RTX 9999",
        "driver": HOSTED, "power_mode": HOME, "os": f"Linux 6.1-{HOSTNAME}"})
    monkeypatch.setattr(problem_report.platform, "release", lambda: f"6.8.0-45-{HOSTNAME}")
    monkeypatch.setattr(problem_report.platform, "system", lambda: "Linux")


def _report(house, *extra, code=0):
    got = cli.main(["report", "--root", str(house["root"]), "--site", str(house["site"]), "--log-file", str(house["log"]),
                    "--check-output", str(house["check"]), "--out", str(house["out"]), "--force", *extra])
    assert got == code
    return house["out"].read_text() if code == 0 else ""


def _leaked(text, planted):
    low = text.casefold()
    return [p for p in planted if p.casefold() in low]


def test_the_default_level_holds_nothing_of_the_household(house):
    text = _report(house)
    assert "Level: minimal" in text
    assert _leaked(text, (*NEVER, *HOUSE_WORDS, SPOKEN, TYPED_NAME, "heron")) == []


def test_detailed_holds_nothing_of_the_household_either(house):
    text = _report(house, "--level", "detailed", "--moment", "last")
    assert _leaked(text, (*NEVER, *HOUSE_WORDS, SPOKEN, TYPED_NAME, "heron")) == []


def test_household_words_adds_names_and_nothing_else(house):
    text = _report(house, "--level", "household-words", "--moment", "last")
    assert _leaked(text, (*NEVER, SPOKEN, TYPED_NAME, "heron")) == []
    for word in HOUSE_WORDS:
        assert word in text
    assert f"[#1={ROOM}]" in text   # a log line's place, because its whole value is a room of this household


def test_spoken_words_only_when_asked_and_keys_and_addresses_masked(house):
    text = _report(house, "--level", "household-words", "--moment", "0123456789ab", "--include-spoken-words")
    assert SPOKEN in text and "I said heron" in text
    assert _leaked(text, NEVER) == []   # the private and off-the-record turns of the moment included
    assert "You chose to include spoken words" in text


@pytest.mark.parametrize("extra", [("--include-spoken-words",), ("--include-spoken-words", "--moment", "last"),
                                   ("--include-spoken-words", "--level", "household-words")])
def test_spoken_words_need_a_moment_and_the_household_level(house, extra, capsys):
    _report(house, *extra, code=2)
    assert "needs --moment" in capsys.readouterr().err
    assert not house["out"].exists()


def test_what_the_report_does_hold(house):
    text = _report(house)
    for line in ("- commit: aaaaaaaaaaaa", "- distribution:", "- system: Linux 6.8.0", "- processor: other",
                 "- graphics: NVIDIA RTX 9999", "- memory: 32 GB", "- llm: qwen 8B, house network, key yes",
                 "- hosted model: other, hosted, key yes", "- language: other", "- core: fail",
                 "  - port: fail (refused)", "  - household-file: fail (missing)", "- room: FAIL", "- accounts: PASS",
                 "ERROR pkg/mod.py x2-3: could not reach the speaker in %s", "pkg/mod.py:9 in reply", "BrainError",
                 "- request log, model HTTP status 503: 1", "- request log, model error BrainError: 1",
                 "- request log, outcome error: 1", "- request log, tool other: 1", "- request log, tool set_timer: 1",
                 "- from the service log, outcome timeout: 1", "- saved: 1"):
        assert line in text, line
    assert "lines not recognized, and left out: 0" not in text
    assert "## Household words" not in text and "min ago" not in text and "core_total ms" not in text


def test_detailed_adds_the_numbers(house):
    text = _report(house, "--level", "detailed")
    for line in ("#2=3", "min ago", "- core_total ms: median 5000, max 5000", "- model total_ms: median 40, max 40",
                 "- turn_deadline_s: 7", "x3: could not reach the speaker in %s"):
        assert line in text, line


def test_it_writes_a_private_file_shows_it_and_says_how_to_send(house, capsys):
    text = _report(house)
    assert stat.S_IMODE(house["out"].stat().st_mode) == 0o600
    printed = capsys.readouterr().out
    assert text in printed and "NOTHING HAS BEEN SENT" in printed and "hello@onmysayso.org" in printed
    link = next(w for w in printed.split() if w.startswith("https://github.com/"))
    assert "template=problem-report.yml" in link and "body=" not in link and "report=" not in link


@pytest.mark.parametrize("change", [{"may_leave_house": False}, {"may_leave_house": None}, {"may_leave_house": "yes"},
                                    {"role": "teen"}, {"role": "child"}, {"role": None}])
@pytest.mark.parametrize("level", ["minimal", "detailed", "household-words"])
def test_a_moment_that_may_not_go_gives_nothing(house, change, level):
    path = house["out"].parent / "state" / "marked-moments" / "0123456789ab.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    spoken = ["--include-spoken-words"] if level == "household-words" else []
    text = _report(house, "--level", level, "--moment", "last", *spoken)
    section = text.split('## Saved "that was wrong" moments')[1].split("##")[0]
    assert section.split() == ["-", "saved:", "0", "-", "chosen", "moment:", "withheld", "(it", "may", "not", "leave", "the",
                               "house,", "or", "is", "not", "an", "adult's)"]
    assert _leaked(text, (SPOKEN, TYPED_NAME, "heron")) == []


@pytest.mark.parametrize("said, secret", [
    ("the door code is 4 8 1 5", "8 1 5"), ("my PIN: 4815", "4815"), ("the wifi password, it's Tr0ub4dor", "Tr0ub4dor"),
    ("the api key abcd1234efgh", "abcd1234"), ("it is 4 8 1 5", "8 1 5"), ("call 555.123.4567", "4567"),
    ("reach fe80::1 now", "fe80"), ("10 dot 0 dot 0 dot 7", "0 dot 7"), ("look in /home", "/home"),
    ("open ~/notes", "notes"), ("ask nas.fritz.box", "fritz"), ("come to 12 Maple Street", "Maple"),
    ("use AA:BB:CC:DD:EE:FF", "BB:CC"), ("see C:\\Users\\zed", "zed"), ("the PIN is blue horse", "blue horse"), ("go to http://vaultbox:81/?u=zed", "u=zed"),
    ("mail zed@vaultbox", "zed@"), ("join !abc:vaultbox", "vaultbox"), ("say sk-abcdef", "abcdef"),
    ("read eyJhbGc.eyJzdWI.sig9", "sig9"), ("type Zk3Zk3Zk3Zk3Zk3Zk3 now", "Zk3")])
def test_masking_covers_the_usual_written_forms(said, secret):
    assert secret not in problem_report.mask(said)
    assert problem_report.mask("turn on the lamp and/or the fan at 9") == "turn on the lamp and/or the fan at 9"


@pytest.mark.parametrize("shape", ["sk-proj-abc123DEF456", "sk-abcdef", "ghp_abcdef123456", "555 123 4567", "aa-bb-cc-dd-ee-ff",
                                   "aabbccddeeff", "192-168-1-7", "ip 10 0 0 1", "Zk3" * 8])
def test_a_key_phone_or_device_address_is_not_a_household_word(shape):
    words = problem_report.household_words({"places": {shape: {}}, "devices": [{"device_id": shape, "user": shape}],
                                            "people": {"Quimby": {}}}, None)
    assert words == {"people": ["Quimby"], "rooms": [], "devices": [], "places": [], "hosts": []}


def test_ordinary_device_names_are_household_words():
    words = problem_report.household_words({"devices": [{"device_id": n} for n in ("attic-puck-7", "esp32-s3-box-3")]}, None)
    assert words["devices"] == ["attic-puck-7", "esp32-s3-box-3"]


def test_a_host_label_that_is_an_address_is_not_a_name(house):
    site = house["site"]
    site.write_text(site.read_text().replace(f"[hosts.{HOSTNAME}]", f'[hosts."{LAN}"]').replace(
        f'host = "{HOSTNAME}"', f'host = "{LAN}"'))
    assert LAN not in _report(house, "--level", "household-words")


@pytest.mark.parametrize("folder, said", [("request-log", "- request log: not readable (PermissionError"),
                                          ("marked-moments", "not readable (PermissionError)")])
def test_a_folder_it_may_not_read_is_said_to_be_so(house, folder, said):
    path = house["out"].parent / "state" / folder
    path.chmod(0)
    try:
        assert said in _report(house)
    finally:
        path.chmod(0o700)


def test_it_does_not_overwrite(house):
    house["out"].write_text("mine")
    got = cli.main(["report", "--root", str(house["root"]), "--site", str(house["site"]), "--no-journal",
                    "--out", str(house["out"])])
    assert got == 2 and house["out"].read_text() == "mine"


def test_it_does_not_write_through_a_link(house, tmp_path):
    target = tmp_path / "victim"
    target.write_text("mine")
    house["out"].symlink_to(target)
    got = cli.main(["report", "--root", str(house["root"]), "--site", str(house["site"]), "--no-journal",
                    "--out", str(house["out"]), "--force"])
    assert got == 2 and target.read_text() == "mine"


def test_a_line_of_nothing_but_placeholders_is_no_template(tmp_path):
    module = tmp_path / "libs" / "x" / "src" / "m.py"
    module.parent.mkdir(parents=True)
    module.write_text('import logging\nlog = logging.getLogger("m")\nlog.warning("%s: %s", 1, 2)\n')
    reader = report_logs.Reader(report_logs.read_source(tmp_path), numbers=True)
    reader.feed([(None, f"WARNING m: {PERSON}: {PRIVATE}")])
    assert reader.out.entries == {} and reader.out.dropped == 1
