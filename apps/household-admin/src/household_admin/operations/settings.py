"""Settings and health: language and waiting, the raw file, backups, checks and restarts."""

from __future__ import annotations

import json
import time
from typing import Any

from onmysayso_voice.stt_hints import clean_words

from household_admin import live
from household_admin.engine import Context
from household_admin.files import HIDDEN, hide, hide_toml, set_toml, unhide, unhide_toml
from household_admin.operations import registry
from household_admin.operations.common import no_new_password, SATELLITE, STR, set_or_drop
from household_admin.registry import Restart, Right
from household_admin.shapes import choice, flag, listing, maybe, number, problems, table, text, thing
from household_admin.store import DEVICE_ID, SCRIPT_NAME, Draft, Refused
from household_admin.words import satellite_name, sound_labels

_CHECK = thing({"id": STR, "title": STR, "state": choice("ok", "warn", "bad", "unknown"), "says": STR, "next": STR})
_WAITING = thing({"core": maybe(number()), "satellites": listing(thing({"id": STR, "name": STR, "since": number()})), "how": STR})
_APPLY = thing({
    "state": choice("draft", "applied", "in_use"),
    "message": STR,
    "command": STR,
    "applied_at": maybe(number()),
    "in_use_since": maybe(number()),
})


def waiting(ctx: Context, *, apply_state: dict[str, Any] | None = None) -> dict[str, Any]:
    now, labels = ctx.ws.waiting(), ctx.ws.current().draft.labels
    state = apply_state if apply_state is not None else ctx.live.apply_status()
    core = None if state["state"] == "in_use" else now["core"]
    return {"core": core, "satellites": [{"id": i, "name": satellite_name(labels, i), "since": t} for i, t in now["satellites"].items()], "how": ctx.live.gaps().get("restart", "")}


@registry.read("settings.show", "Shows language, waiting times, own words, time zone, version, apply state, and what waits for a restart.",
               gives=thing({"language": maybe(STR), "longest_wait_s": number(), "one_moment_after_s": number(), "children_games": flag(), "words": listing(STR), "time_zone": STR, "time_zone_note": STR, "version": STR,
                            "demo": flag(), "folder": STR, "problem": STR, "unseen_keys": listing(STR), "waiting": _WAITING, "apply": _APPLY}))
def show(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    now = ctx.ws.current()
    h = now.draft.household
    apply_state = ctx.live.apply_status()
    return {"language": h.get("language", "English"), "longest_wait_s": h.get("turn_deadline_s", 3.0), "one_moment_after_s": h.get("wait_line_after_s", 1.0),
            "children_games": bool(h.get("questions_allow_children", False)), "words": list(h.get("words") or []), "time_zone": time.strftime("%Z"), "time_zone_note": ctx.live.gaps().get("time_zone", ""), "version": live.version(),
            "demo": ctx.live.demo, "folder": "a made-up household" if ctx.live.demo else str(ctx.ws.root), "problem": now.problem, "unseen_keys": list(now.unseen_keys), "waiting": waiting(ctx, apply_state=apply_state),
            "apply": apply_state}


@registry.edit("settings.set_words", "Sets the household's own words and names for speech recognition.", needs=("words",),
               takes={"words": listing(text("a word or short phrase", longest=120), most=1000)})
def set_words(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    cleaned = list(clean_words(args["words"]))
    if cleaned:
        draft.household["words"] = cleaned
    else:
        draft.household.pop("words", None)
    return f"Save {len(cleaned)} household word(s) for speech recognition" if cleaned else "Clear household words for speech recognition"


@registry.edit("settings.set_basics", "Changes the language of the answers, how long it may take, and whether children may play the question game.", needs=(), takes={
    "language": {**text("such as English; any: the language of the question", longest=40), "type": "string"}, "longest_wait_s": number(1, 300), "one_moment_after_s": number(0, 60, what="0: never"),
    "children_games": flag()})
def set_basics(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    h = draft.household
    if "language" in args:
        value = args["language"].strip()
        set_or_drop(h, "language", None if value.lower() in ("", "any") else value, "English")
    if "longest_wait_s" in args:
        h["turn_deadline_s"] = args["longest_wait_s"]
    if "one_moment_after_s" in args:
        set_or_drop(h, "wait_line_after_s", args["one_moment_after_s"], 1.0)
    if "children_games" in args:
        set_or_drop(h, "questions_allow_children", args["children_games"], False)
    if "language" in args:
        return f"Answer in {args['language'].strip() or 'the language of the question'}"
    return "Change the basic settings"


@registry.read("settings.checks", "Runs the checks: does everything answer, are the settings sound, are the files private.", gives=thing({"checks": listing(_CHECK), "all_well": flag()}))
def checks(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    now = ctx.ws.current()
    rows = [{"id": "settings", "title": "Settings", "state": "bad" if now.problem else "ok", "says": now.problem or "The assistant would start with them.",
             "next": "Repair them below, or undo the last change." if now.problem else ""}]
    for path, title in ((ctx.ws.household_path, "Settings file"), (ctx.ws.secrets_path, "Key file")):
        if path.exists():
            open_to_others = bool(path.stat().st_mode & 0o007)
            rows.append({"id": path.name, "title": title, "state": "warn" if open_to_others else "ok", "says": "Other users of this computer can read it." if open_to_others else "Only its owner can read it.",
                         "next": f"Run: chmod o-rwx {path.name}" if open_to_others else ""})
    for device_id in now.draft.satellites:
        problem = ctx.ws.satellite_problem(now.draft, device_id)
        if problem:
            rows.append({"id": f"satellite-{device_id}", "title": f"Settings of {satellite_name(now.draft.labels, device_id)}", "state": "bad", "says": problem, "next": "Change its settings under Rooms."})
    for name in ctx.ws.put_aside():
        rows.append({"id": f"aside-{name}", "title": "A damaged file", "state": "warn", "says": f"admin/{name} could not be used and was put aside."
                     + (" A change was interrupted then and may be half done: look at the settings." if name.startswith("journal") else " Which key may go where has to be agreed again, under Models." if name.startswith("keys") else ""),
                     "next": "Delete it when you do not need it any more."})
    if now.unseen_keys:
        rows.append({"id": "keys", "title": "Keys", "state": "unknown", "says": f"The settings name {', '.join(now.unseen_keys)}, and this app cannot see them. The core must have them.",
                     "next": "Set them under Models and services, if the core has them from nowhere else."})
    rows += ctx.live.services()
    return {"checks": rows, "all_well": all(r["state"] in ("ok", "unknown") for r in rows)}


@registry.act("settings.restarted", "Restarts what waits for it where that is possible, or notes that you have restarted it yourself.", needs=(), takes={"core": flag(), "satellites": listing(SATELLITE, most=100)},
              gives=thing({"waiting": _WAITING, "done": flag(), "apply": _APPLY}))
def restarted(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    done = ctx.live.restart()
    ctx.ws.restarted(core=args.get("core", True), satellites=args.get("satellites", list(ctx.ws.waiting()["satellites"])))
    apply_state = ctx.live.apply_status()
    return {"waiting": waiting(ctx, apply_state=apply_state), "done": done, "apply": apply_state}


# ------------------------------------------------------------------ the files themselves

_WHOLE = "The whole of the settings is more than an app needs to see, and a secret may stand where nobody expects it."


@registry.read("settings.text", "Gives the settings file as text, with everything secret hidden.", takes={"satellite": SATELLITE}, right=Right.OWNER, page_only=_WHOLE, exact=True, gives=thing({"text": STR, "file": STR}))
def as_text(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    if args.get("satellite"):
        draft = ctx.ws.read()
        if args["satellite"] not in draft.satellites:
            raise Refused("The settings of this satellite are not in this folder.", code="not_found", status=404)
        return {"text": hide_toml(draft.satellites[args["satellite"]]), "file": f"satellites/{args['satellite']}.toml"}
    return {"text": json.dumps(hide(ctx.ws.read().household), ensure_ascii=False, indent=2), "file": "household.json"}


@registry.edit("settings.write_text", "Replaces a settings file by a text of your own. Hidden values stay as they are.", exact=True, needs=("text",), restart=Restart.MAY,
               takes={"text": text(longest=400_000), "satellite": SATELLITE}, page_only="A whole file at once is more than an app should change; every setting has an operation of its own.")
def write_text(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    if args.get("satellite"):
        if args["satellite"] not in draft.satellites:
            raise Refused("The settings of this satellite are not in this folder.", code="not_found", status=404)
        try:
            set_toml(args["text"], {})
        except ValueError as exc:
            raise Refused(f"This is not valid TOML: {exc}.", code="bad_input", status=400) from None
        draft.satellites[args["satellite"]] = unhide_toml(args["text"], draft.satellites[args["satellite"]]).rstrip() + "\n"
        return f"Edit the file of {satellite_name(draft.labels, args['satellite'])}"
    try:
        value = json.loads(args["text"])
    except json.JSONDecodeError as exc:
        raise Refused(f"This is not valid JSON: line {exc.lineno}, column {exc.colno}, {exc.msg}.", code="bad_input", status=400) from None
    if not isinstance(value, dict):
        raise Refused("The settings must be an object, with { at the start.", code="bad_input", status=400)
    draft.household = unhide(value, draft.household)
    no_new_password(ctx.ws.read().household, draft.household)
    draft.policies = ctx.ws.policy_sources(draft)
    return "Edit the settings file"


# ------------------------------------------------------------------ backups

@registry.read("settings.backups", "Lists the backups of the settings that are kept here.", gives=thing({"backups": listing(thing({"id": STR, "at": number(), "name": STR, "size": number()}))}))
def backups(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    return {"backups": ctx.ws.backups()}


@registry.act("settings.make_backup", "Keeps a copy of all settings, satellites and scripts here. Keys, voices and memory are not in it.", needs=(), takes={"name": text(longest=60)},
              gives=thing({"id": STR, "at": number(), "name": STR}))
def make_backup(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    return ctx.ws.backup(args.get("name", "").strip())


_NAMES = thing({"name": text(longest=60), "place": text(longest=40), "room": text(longest=40)}, needs=())
_DOCUMENT = thing({"kind": choice("onmysayso-settings"), "version": number(1, 1), "household": thing({}, more=True), "satellites": table(text(longest=200_000)),
                   "labels": thing({"satellites": table(_NAMES)}, needs=()), "policies": table(text(longest=200_000))}, needs=("kind", "version", "household"), more=True)


def _take_over(ctx: Context, draft: Draft, data: dict[str, Any]) -> None:
    """Everything of a document in place of what is here. Its files get names that this app makes or knows, inside this folder; where the
    scripts are kept is never taken from it, and no file that is there is written over by a script."""
    if wrong := problems(_DOCUMENT, data, "the document"):
        raise Refused(f"This is not a backup of these settings: {'; '.join(wrong[:3])}.", code="bad_input", status=400)
    satellites, scripts = data.get("satellites") or {}, data.get("policies") or {}
    if bad := [n for n in satellites if not DEVICE_ID.fullmatch(n)] + [n for n in scripts if not SCRIPT_NAME.fullmatch(n)]:
        raise Refused(f"The document names a file that has no place here: {bad[0][:80]!r}.", code="bad_input", status=400)
    here = draft.household.get("policy")
    draft.household = unhide(data["household"], draft.household)
    policy = draft.household.get("policy")
    if isinstance(policy, dict):
        folder = ctx.ws.policy_folder(here)
        policy["dir"] = here["dir"] if isinstance(here, dict) and folder is not None else "policies"
        for spec in (policy.get("decisions") or {}).values() if isinstance(policy.get("decisions"), dict) else ():
            name = spec.get("file") if isinstance(spec, dict) else None
            if name is None:
                continue
            if name not in scripts:
                raise Refused(f"The document uses the script {str(name)[:80]!r} and does not bring it.", code="bad_input", status=400)
            if HIDDEN in scripts[name]:
                raise Refused(f"A secret was hidden in the script {name}, so the document does not hold all of it.", hint="Keep keys out of scripts.")
            spec["file"] = draft.add_script(name, scripts[name])
    satellites = {n: unhide_toml(text, draft.satellites.get(n, "")) for n, text in satellites.items()}
    draft.satellites, draft.labels, draft.whole = satellites, sound_labels(data.get("labels") or {}), True


@registry.edit("settings.restore", "Puts the settings back as they were in a backup.", needs=("id",), takes={"id": text(longest=20, pattern=r"[0-9-]+")}, restart=Restart.MAY,
               confirm="All settings, satellites and scripts become what they were then. What is here now is kept as a backup first, and you can undo this.", page_only="Replacing everything at once is left to the owner.")
def restore(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    data = ctx.ws.load_backup(args["id"])
    _take_over(ctx, draft, data)
    return f"Restore the backup of {time.strftime('%-d %B, %H:%M', time.localtime(data['made']))}"


@registry.read("settings.export", "Gives all settings, satellites and scripts as one document to take away, without anything secret.", right=Right.OWNER, page_only=_WHOLE, exact=True,
               gives=thing({"kind": STR, "version": number(), "made": number(), "household": thing({}, more=True), "satellites": table(STR), "labels": thing({}, more=True), "policies": table(STR)}))
def export(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    return ctx.ws.export()


@registry.edit("settings.import", "Takes over a document that was taken away earlier. What was hidden in it stays as it is now.", exact=True, needs=("document",), takes={"document": thing({}, more=True)},
               restart=Restart.MAY, confirm="All settings, satellites and scripts become what is in this document. What is here now is kept as a backup first, and you can undo this.", page_only="Replacing everything at once is left to the owner.")
def take_in(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    _take_over(ctx, draft, args["document"])
    return "Take over a document with settings"
