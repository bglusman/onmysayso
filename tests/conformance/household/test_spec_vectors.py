"""Model-generated policy vectors, checked through the WebSocket protocol only.

``spec/vectors/turn_decision.jsonl`` is produced by the Dafny reference model (``spec/dafny``). Each vector says what a
turn on a device with a given ceiling, bound user, default mode, guest hint and speaker limit must do. A core is checked from
the outside, exactly as the rest of this suite does: one device per (ceiling, user, mode) in the config, a text turn
(with ``privacy_hint`` for the hint or the limit), and what the deterministic fakes saw. Every configurable vector is driven.
Valid spellings such as ``"ADULT"`` and ``" teen "`` are normalized by the config loader. Inputs the device configuration
validator rejects, and vectors with private content already in the prompt, are checked in process instead. The core runs
without the site-configured tools (``NOT_CONFIGURED``), so offers are compared without them; refusals of them are probed.

Per vector, ``test_turn_decision_through_the_protocol`` compares what the protocol shows:

* ``offered_tools``: the tool names in the request the model received, compared as a set (order is not specified; a
  duplicate is a failure);
* ``may_use_hosted``: whether the hosted fake (and not the local one) received that request, compared with the model's
  ``may_use_hosted_if_set``, because the mode here is the device's setting (a mode somebody says is checked in process);
* ``guest``: whether the reply starts with the guest marker.

``test_dispatch_refuses_through_the_protocol`` exercises dispatch: the fake model is told (``[call:NAME]``) to call every
tool the decision does NOT allow, offered or not, and the tool result the core hands back to the model must be a refusal,
by the convention of ``onmysayso_tools``: ``refused:`` for a policy refusal (caps, private turn, child) and ``error:`` for an
unknown tool. Allowed tools are not called (their bodies have side effects). For ``office_light`` the Home Assistant fake
must also see no request. Only the refusal class is compared (``refused`` vs ``error``), not which of caps, private or
child refused.

What the protocol cannot show, and so is checked only in process (``core-py/tests/test_spec_vectors.py``) by cores that can:
the capability set itself. No tool as a whole needs LOCKS, PURCHASES, READ_PRIVATE_MEMORY, HOSTED_AUDIO or PRIVACY_OVERRIDE,
so a core that grants those to a child or a guest passes this runner; the high-harm and privacy-override properties are
therefore proved in the model and checked in process, not here. Also unobserved here: ``logs_text``, ``no_store``,
``private_turn``, ``holds_private``, ``child``, ``profile``, ``basis``, ``person`` and ``permissions`` of the decision, dispatch
after a withdrawn identity, and whether off-the-record or guest turns persist.

Known gaps (``--spec-known-gaps FILE``): one ``id field[,field...]`` per line (``dispatch`` names the dispatch probe of that decision). A listed vector must differ from the model in
exactly those fields: no difference at all fails (the gap is closed: remove the line), a difference in any other field fails
(a regression hiding behind a known gap), and the expected difference is reported as XFAIL. An id that is not a driven vector,
or a field that is not one of the compared fields, is an error.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "spec_vectors"))
sys.path.insert(0, str(HERE.parent / "client_protocol"))
import household_harness  # noqa: E402
import vectors as sv  # noqa: E402
from household_harness import Household  # noqa: E402
from ws_client import text_of  # noqa: E402

GUEST_MARKER = "Guest mode, I won't remember this. "
COMPARED = ("offered_tools", "may_use_hosted", "guest")
FIELDS = (*COMPARED, "dispatch")
# Tools a site has to configure; this suite's config has none of them.
NOT_CONFIGURED = {"home_assistant", "run_program", "questions_game", "set_listening_mode", "media", "recipe"}

DRIVEN = sv.load("turn_decision")


def _device_id(i: dict[str, Any]) -> str:
    # the ceiling is used verbatim (spaces, case, empty) in the config, so the id is a digest of it, not the text
    digest = hashlib.sha1(repr((i["ceiling"], i["user"], i["mode"], i["guest_hint"], i["limit"], i["prefer_hosted"])).encode("utf-8")).hexdigest()[:12]
    return f"sv-{digest}"


def _configurable(i: dict[str, Any]) -> bool:
    """The protocol can only start devices accepted by the configuration validator."""
    ceiling = i["ceiling"].strip().lower()
    user = i["user"]
    return (not i["context_private"]
            and ceiling in {"adult", "teen", "household", "guest", "child", "unknown"}
            and not (ceiling == "adult" and user is None)
            and not (ceiling in {"household", "guest"} and user is not None))


PROTOCOL = [v for v in DRIVEN if _configurable(v["input"])]


def _specs() -> tuple[dict[str, Any], ...]:
    # Isolate each vector's named person so private memory from an earlier vector cannot affect its authority.
    seen: dict[str, dict[str, Any]] = {}
    for v in PROTOCOL:
        i = v["input"]
        seen[_device_id(i)] = {
            "device_id": _device_id(i),
            "user": _device_id(i) if i["user"] is not None else None,
            "ceiling": i["ceiling"],
            "default_mode": i["mode"],
        }
    return tuple(seen.values())


def _household(request: pytest.FixtureRequest, prefer_hosted: bool) -> Iterator[Household]:
    server_cmd = request.config.getoption("--server-cmd")
    if not server_cmd:
        pytest.skip("household conformance tests require --server-cmd (or CONFORMANCE_SERVER_CMD)")
    mp = pytest.MonkeyPatch()
    mp.setattr(household_harness, "DEVICE_SPECS", _specs())
    with tempfile.TemporaryDirectory(prefix="hh-spec-") as root:
        hh = Household(server_cmd, Path(root), prefer_hosted=prefer_hosted)
        try:
            hh.start()
            yield hh
        finally:
            hh.teardown()
            mp.undo()


@pytest.fixture(scope="module")
def hh_local(request: pytest.FixtureRequest) -> Iterator[Household]:
    yield from _household(request, prefer_hosted=False)


@pytest.fixture(scope="module")
def hh_hosted(request: pytest.FixtureRequest) -> Iterator[Household]:
    yield from _household(request, prefer_hosted=True)


def _turn(hh: Household, vec_input: dict[str, Any], text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one text turn on the vector's device; return the reply messages and every model request (local + hosted)."""
    hh.local_llm.clear()
    hh.hosted_llm.clear()
    hh.ha.clear()
    conn = hh.connect(_device_id(vec_input))
    hh.start_text(conn, text, privacy_hint="guest" if vec_input["guest_hint"] else vec_input["limit"])
    msgs = conn.until("reply.done", timeout=10.0)
    assert msgs and msgs[-1].get("reason") == "complete", msgs
    served = sorted(hh.hosted_llm.requests + hh.local_llm.requests, key=lambda r: r["time"])
    return msgs, served


def test_known_gaps_name_real_vectors_and_fields(request: pytest.FixtureRequest) -> None:
    gaps = sv.known_gaps(request.config.getoption("--spec-known-gaps"), FIELDS)
    unknown = sorted(set(gaps) - {v["id"] for v in DRIVEN})
    assert not unknown, f"--spec-known-gaps lists ids that are not turn_decision vectors: {unknown}"
    no_probe = sorted(i for i, f in gaps.items() if "dispatch" in f and i not in {v["id"] for v in DISPATCH})
    assert not no_probe, f"'dispatch' is listed on ids that have no dispatch probe (only the first vector of each decision does): {no_probe}"


@pytest.mark.parametrize("vec", PROTOCOL, ids=sv.ids(PROTOCOL))
def test_turn_decision_through_the_protocol(
    request: pytest.FixtureRequest, vec: dict[str, Any], hh_local: Household, hh_hosted: Household
) -> None:
    i, want = vec["input"], vec["expected"]
    gaps = sv.known_gaps(request.config.getoption("--spec-known-gaps"), FIELDS)
    hh = hh_hosted if i["prefer_hosted"] else hh_local
    msgs, served = _turn(hh, i, "hello there")
    assert len(served) == 1, f"expected exactly one model request, got {len(served)}"
    offered = served[0]["tools"]
    assert len(offered) == len(set(offered)), f"{vec['id']}: a tool is offered twice: {offered}"
    got = {
        "offered_tools": set(offered),
        "may_use_hosted": bool(hh.hosted_llm.requests),
        "guest": text_of(msgs).startswith(GUEST_MARKER),
    }
    # the vector's mode is configured here as the device's setting, which keeps words at home (the model's "if_set")
    wanted = {"offered_tools": set(want["offered_tools"]) - NOT_CONFIGURED, "may_use_hosted": want["may_use_hosted_if_set"],
              "guest": want["guest"]}
    diff = {k: {"core": got[k], "model": wanted[k]} for k in COMPARED if got[k] != wanted[k]}
    if vec["id"] in gaps:
        pinned = gaps[vec["id"]] - {"dispatch"}
        if not diff and not pinned:
            pass  # a dispatch-only gap: the protocol fields are expected to match
        elif not diff:
            pytest.fail(f"{vec['id']} is listed as a known gap but the core now matches the model: remove it from the gaps file")
        assert set(diff) == pinned, f"{vec['id']}: known gap pinned to {sorted(pinned)} but the core differs in {sorted(diff)}: {diff}"
        if pinned:
            pytest.xfail(f"known gap in {sorted(pinned)}: {diff}")
        return
    assert not diff, f"{vec['id']} input={i}: core differs from the model: {diff}"


# ------------------------------------------------------------------------------------------------ dispatch
# One probe per distinct decision input (dispatch does not depend on prefer_hosted).
_SEEN: set[tuple[Any, ...]] = set()
DISPATCH: list[dict[str, Any]] = []
for _v in PROTOCOL:
    _key = (_v["input"]["ceiling"], _v["input"]["user"], _v["input"]["mode"], _v["input"]["guest_hint"], _v["input"]["limit"])
    if _key not in _SEEN:
        _SEEN.add(_key)
        DISPATCH.append(_v)


def _refusal_class(result: str) -> str:
    low = result.strip().lower()
    if low.startswith("refused"):
        return "refused"
    if low.startswith("error"):
        return "error"
    return "executed"


@pytest.mark.parametrize("vec", DISPATCH, ids=sv.ids(DISPATCH))
def test_dispatch_refuses_through_the_protocol(request: pytest.FixtureRequest, vec: dict[str, Any], hh_local: Household) -> None:
    i, disp = vec["input"], vec["expected"]["dispatch"]
    gaps = sv.known_gaps(request.config.getoption("--spec-known-gaps"), FIELDS)
    hh = hh_local
    bad: dict[str, str] = {}
    for group in (g for g in disp if g != "allowed"):
        want_class = "error" if group == "unknown_tool" else "refused"
        for name in disp[group]:
            msgs, served = _turn(hh, i, f"[call:{name}] hello")
            tool_msgs = [m for m in served[-1]["messages"] if isinstance(m, dict) and m.get("role") == "tool"] if served else []
            result = str(tool_msgs[-1].get("content")) if tool_msgs else "<no tool result: the call was not made to the core>"
            if _refusal_class(result) != want_class:
                bad[name] = f"{group}: expected {want_class}, the model was told {result!r}"
            if name == "office_light" and hh.ha.requests:
                bad[name] = f"{group}: a refused office_light still reached Home Assistant"
    if "dispatch" in gaps.get(vec["id"], frozenset()):
        if not bad:
            pytest.fail(f"{vec['id']} is listed as a known dispatch gap but every unallowed tool is now refused: remove 'dispatch' from the gaps file")
        pytest.xfail(f"known dispatch gap: {sorted(bad)}")
    assert not bad, f"{vec['id']} input={i}: tools that were not refused: {bad}"
