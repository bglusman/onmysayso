"""`onmysayso setup plan | apply | rollback`: plan first (read-only), apply exactly the plan that was reviewed."""

from __future__ import annotations

import argparse
import hashlib
import os
from collections.abc import Mapping
from typing import Any
import secrets
import shlex
import sys
import time
from pathlib import Path

from onmysayso_infra import ssh_transport as ssh
from onmysayso_infra.engine import (Journal, Plan, Step, StepError, apply, host_lock, make_plan, rollback,
                                     set_source_provider, changed_in_place, installed_versions, valid_commit)
from onmysayso_infra.manifest import Manifest, ManifestError, find_manifests, load_manifests
from onmysayso_infra.repairs import REPAIRS, RepairError, repair_steps
from onmysayso_infra.setup import SetupError, component_variables, listens, steps_for_host
from onmysayso_infra.site import Site, SiteError, find_site_file, load_site
from onmysayso_infra.targets import LocalTarget, SshTarget


def add_parsers(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    r = sub.add_parser("repair", help="guided repairs: " + "; ".join(f"{k} ({v})" for k, v in REPAIRS.items()))
    rs = r.add_subparsers(dest="setup_command", required=True)
    for name, helptext in (("plan", "show what the repair would change; changes nothing"), ("apply", "apply a reviewed repair plan"),
                           ("rollback", "undo a repair run")):
        p = rs.add_parser(name, help=helptext)
        p.add_argument("--site")
        p.add_argument("--root")
        p.add_argument("--host")
        p.add_argument("--destdir")
        p.add_argument("repair", choices=sorted(REPAIRS))
        p.add_argument("--component", required=True)
        if name == "apply":
            p.add_argument("--plan-hash", required=True)
            p.add_argument("--yes", action="store_true")
        if name == "rollback":
            p.add_argument("run_id")
            p.add_argument("--yes", action="store_true", help="skip the confirmation")
    s = sub.add_parser("setup", help="plan, apply and roll back an install (dry run first)")
    ss = s.add_subparsers(dest="setup_command", required=True)
    for name, helptext in (("plan", "show what would change; changes nothing"), ("apply", "apply a reviewed plan"),
                           ("rollback", "undo a run")):
        p = ss.add_parser(name, help=helptext)
        p.add_argument("--site", help="site file")
        p.add_argument("--root", help="repository root holding the manifests")
        p.add_argument("--host", help="host name from the site file (default: the only host)")
        p.add_argument("--component", action="append", help="only this component (repeatable)")
        p.add_argument("--destdir", help="act under this directory instead of / (staging and tests)")
        p.add_argument("--repo", help="git checkout that `tree` steps archive from (default: --root)")
        if name == "apply":
            p.add_argument("--plan-hash", required=True, help="the hash `setup plan` printed")
            p.add_argument("--yes", action="store_true", help="skip the single confirmation (the hash is still checked)")
        if name == "rollback":
            p.add_argument("run_id")
            p.add_argument("--yes", action="store_true", help="skip the confirmation")


def _argvs(v: Any) -> str:
    cmds = v if v and isinstance(v[0], list) else [v]
    return " ; ".join(" ".join(map(str, c)) for c in cmds)


def describe(step: Step) -> str:
    """What the step will do, in full, so the reviewed plan shows commands and content, not just ids. File content is shown by its SHA-256
    prefix and size (it is not secret: secret values are never in a plan). A run step shows its command, its check and its undo, untruncated."""
    p = step.params
    if step.kind == "run":
        undo = p["undo"] if p["undo"] == "none" else _argvs(p["undo"])
        return f"run: {_argvs(p['argv'])}\n        done when: {_argvs(p['check'])}\n        undo: {undo}" + (f"\n        creates: {', '.join(p['creates'])}" if p.get("creates") else "")
    if step.kind in ("file", "unit"):
        body = str(p.get("content", ""))
        return f"{step.kind}: {p.get('path') or p.get('name')} mode {p.get('mode', '0644')} content sha256 {hashlib.sha256(body.encode()).hexdigest()[:12]} ({len(body)} bytes)"
    if step.kind in ("tree", "staging"):
        return f"tree: {p['dest']} from commit {p['commit'][:12]} of the controller's checkout"
    if step.kind == "secret-file":
        return f"secret-file: {p['path']} mode {p['mode']} generates {', '.join(p['names'])} on the host (values never shown)"
    return f"{step.kind}: " + ", ".join(f"{k}={v}" for k, v in p.items() if k != "content")


def describe_undo(kind: str, p: Mapping[str, Any]) -> str:
    """What undoing the step does (the preview before a rollback)."""
    if kind == "run":
        if p.get("restore"):
            return f"restore the previous {', '.join(p['restore'])} from saved copies, or remove any this run created"
        return "run: " + ("nothing (leaves behind: " + str(p.get("leaves_behind", "")) + ")" if p["undo"] == "none" else _argvs(p["undo"]))
    if kind == "file":
        return f"restore the previous {p['path']} from its saved copy, or remove it if the run created it"
    if kind == "unit":
        return f"stop {p['name']}, restore its previous unit file and enabled/running state, or remove it if the run created it"
    if kind == "dir":
        return f"remove {p['path']} if empty and created by the run, else restore its previous mode"
    if kind == "secret-file":
        return f"remove {p['path']} if the run created it (an existing secret file is never removed)"
    if kind in ("tree", "staging"):
        return f"remove {p['dest']} if the run created it"
    if kind == "mode":
        return f"restore the previous mode of {p['path']}"
    return f"undo {kind}"


def _again(a: argparse.Namespace, command: str, site_path: Path, *extra: str) -> str:
    """What was typed, ready to paste, with `command` in place of the one it had. sudo finds neither `uv` nor a virtualenv, and does not
    keep $ONMYSAYSO_SITE or the home directory, so the program and the site file are named by their places."""
    group, _, *rest = a.typed
    if not any(w == "--site" or w.startswith("--site=") for w in rest):
        rest = ["--site", str(site_path.resolve()), *rest]
    return shlex.join([*_program(a), group, command, *rest, *extra])


def _program(a: argparse.Namespace) -> list[str]:
    """This program by its place, with sudo when it changes this computer. (Under sudo now, the next command is still typed without.)"""
    sudo = ["sudo"] if a.needs_root and (os.geteuid() != 0 or "SUDO_UID" in os.environ) else []
    return [*sudo, str(Path(sys.executable).with_name("onmysayso"))]


def _confirmed(question: str) -> bool:
    try:
        return input(question).strip() == "yes"
    except EOFError:   # no terminal to ask on
        print("\nNobody is here to answer. Pass --yes to go ahead without being asked.")
        return False


def _root_of(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    here = Path.cwd().resolve()
    for q in (here, *here.parents):
        if (q / "deploy").is_dir() and (q / "apps").is_dir():
            return q
    raise SetupError("no repository root found above the current directory; pass --root (manifests are only read from a repository checkout)")


def _steps(a: argparse.Namespace, site: Site, manifests: Mapping[str, Manifest], host: str) -> list[Step]:
    if getattr(a, "command", "") == "repair":
        comp = a.component if isinstance(a.component, str) else (a.component or [""])[0]
        name = a.repair or ""
        if site.components.get(comp) is None or site.components[comp].host != host:
            raise SetupError(f"component {comp!r} is not placed on host {host!r}")
        return repair_steps(name, site, manifests, comp, component_variables(site, manifests, comp))
    return steps_for_host(site, manifests, host, a.component or None)


def _context(a: argparse.Namespace, runner: ssh.Runner, *, need_plan: bool = True) -> tuple[Plan, LocalTarget | SshTarget, str, Path, list[str]]:
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    site_path = find_site_file(a.site, os.environ, Path.cwd(), xdg)
    if site_path is None:
        raise SetupError("no site file found: write one with `onmysayso site init`, or name yours with --site")
    site = load_site(site_path)
    root = _root_of(a.root)
    manifests = load_manifests(find_manifests(root))
    host = a.host or (next(iter(site.hosts)) if len(site.hosts) == 1 else "")
    if host not in site.hosts:
        raise SetupError("choose a host with --host (one of: " + ", ".join(site.hosts) + ")")
    a.needs_root = site.hosts[host].transport == "local" and not a.destdir
    a.site_path = site_path
    a.summaries = {cid: m.summary for cid, m in manifests.items()}
    if a.setup_command != "plan" and a.needs_root and os.geteuid() != 0:
        raise SetupError("this changes the system, so it needs root. Run it again as:\n  " + _again(a, a.setup_command, site_path))
    state = ssh.state_dir(dict(os.environ), Path.home())
    source_repo = Path(a.repo) if getattr(a, "repo", None) else root
    set_source_provider(
        lambda commit: ssh.git_archive(source_repo, commit),
        date_fn=lambda commit: ssh.git_commit_date(source_repo, commit),
    )
    target: LocalTarget | SshTarget
    if site.hosts[host].transport == "ssh":
        if a.destdir:
            raise SetupError("--destdir is for local hosts only")
        cfg = ssh.write_ssh_config([h for h in site.hosts.values() if h.transport == "ssh"], state)
        target = SshTarget(site.hosts[host], cfg, runner)
        ok, _ = ssh.SshProbes(site.hosts[host], cfg, runner).ping()
        if not ok:
            raise SetupError(f"host {host!r} is unreachable; check the key and run: onmysayso site trust {host}")
    else:
        target = LocalTarget(Path(a.destdir) if a.destdir else None, runner)
    host_id = f"{host}@{site.hosts[host].address}"
    try:
        plan = make_plan(_steps(a, site, manifests, host), target, host_id) if need_plan else Plan((), "")   # a rollback reads the journal, not the current site
    except PermissionError as e:
        if not a.needs_root or os.geteuid() == 0:
            raise
        raise SetupError(f"what is installed can only be compared by root ({e.filename}). Run it again as:\n  " + _again(a, a.setup_command, site_path)) from e
    only = [a.component] if isinstance(a.component, str) else a.component or None
    return plan, target, host_id, state, listens(site, manifests, host, only) if a.setup_command == "plan" else []


def _print_go_back(updates: Mapping[str, str | None], journal: Journal, host: str) -> None:
    print("To go back, set the version you want in the site file and apply it:")
    for comp, replaced in updates.items():
        if replaced:
            print(f'  {comp}: this run replaced {replaced}: `commit = "{replaced}"`')
        print(f"  {comp}: versions installed on this host, newest first:")
        versions = installed_versions(journal, comp, host=host)[:6]
        for commit, run_id, outcome in versions:
            print(f"    {commit}  run {run_id}  {outcome}")
        if not versions:
            print("    none is recorded")
    print("  Then run: onmysayso setup plan")
    print("  Then run: onmysayso setup apply --plan-hash <hash>")


def run(a: argparse.Namespace, runner: ssh.Runner = ssh.subprocess_runner) -> int:
    try:
        plan, target, host, state, reachable = _context(a, runner, need_plan=a.setup_command != "rollback")
    except (SiteError, ManifestError, SetupError, RepairError, StepError, ssh.TransportError, ValueError, OSError) as e:
        print(f"onmysayso setup: error: {e}", file=sys.stderr)
        return 2
    todo = plan.todo
    if a.setup_command == "plan":
        print(f"Manifests from: {_root_of(a.root)}")
        for ps in plan.steps:
            print(f"  {'ok  ' if ps.satisfied else 'TODO'}  {ps.step.id}  ({ps.step.kind})")
            if not ps.satisfied:
                print(f"        {describe(ps.step)}")
        for line in reachable:
            print(line)
        print("In short:")
        for comp in dict.fromkeys(ps.step.id.split("/", 1)[0] for ps in plan.steps):
            left = sum(ps.step.id.split("/", 1)[0] == comp for ps in todo)
            print(f"  {comp}: {a.summaries.get(comp, '')} - " + (f"{left} step(s) to do" if left else "nothing to do"))
        print(f"{len(todo)} of {len(plan.steps)} step(s) to do on {host}. Plan hash: {plan.hash}")
        print("Dry run: nothing was changed. Apply with:")
        print("  " + _again(a, "apply", a.site_path, "--plan-hash", plan.hash))
        return 0
    state.mkdir(parents=True, exist_ok=True)
    state.chmod(0o700)
    journal = Journal(state / "journal.jsonl")
    if a.setup_command == "rollback":
        for sid in journal.steps_done(a.run_id):
            rec_host = journal.recorded(a.run_id, sid).get("host")
            if host and rec_host and rec_host != host:
                print(f"onmysayso setup: error: run {a.run_id} was applied to host {rec_host!r}, not {host!r}. Nothing was changed.", file=sys.stderr)
                return 2
        updates = changed_in_place(journal, a.run_id)
        if updates:
            print(f"Refusing to roll back run {a.run_id}: it replaced code on an existing installation.")
            _print_go_back(updates, journal, host)
            print("Nothing was changed.")
            return 1
        done = [sid for sid in reversed(journal.steps_done(a.run_id)) if journal.state(a.run_id, sid) == "done"]
        restart = journal.to_restart(a.run_id, undoing=bool(done))
        unfinished = [sid for sid in journal.steps_done(a.run_id) if journal.state(a.run_id, sid) in ("started", "failed")]
        if not done and not restart:
            print(f"Run {a.run_id} has nothing to undo (unknown run, or nothing finished).")
            known = [r for r in journal.runs(host) if r != a.run_id]
            if known:
                print("Runs on this host, newest first: " + ", ".join(known))
            if unfinished:
                print(f"Look at what did not finish: {', '.join(unfinished)}")
            return 1 if unfinished else 0
        print(f"Rolling back run {a.run_id} on {host} undoes, newest first:")
        for sid in done:
            rec = journal.recorded(a.run_id, sid)
            print(f"  {sid}  ({rec.get('kind')})  " + describe_undo(str(rec.get("kind")), rec.get("params") or {}))
        for sid in restart:
            print(f"  {sid}  start it again, so that it reads its restored files")
        if not getattr(a, "yes", False) and not _confirmed("Undo these? Type 'yes': "):
            print("Nothing was changed.")
            return 1
        lock_site = getattr(a, "site_path", None) or (state / "journal.jsonl")
        try:
            with host_lock(state, lock_site, host):
                try:
                    undone, attention = rollback(plan, target, journal, a.run_id, host=host)
                except (StepError, OSError, ssh.TransportError) as e:
                    print(f"onmysayso setup: error: {e}. The undo is not finished: run the same command again", file=sys.stderr)
                    return 2
        except (StepError, OSError) as e:
            print(f"onmysayso setup: error: {e}", file=sys.stderr)
            return 2
        print(f"Undid {len(undone)} step(s): {', '.join(undone) or 'none'}.")
        if attention:
            print(f"Needs a person (unfinished, or kept because it pre-existed): {', '.join(attention)}")
        return 1 if attention else 0
    if a.plan_hash != plan.hash:
        print("onmysayso setup: error: the plan changed since it was reviewed; run `setup plan` again", file=sys.stderr)
        return 2
    if not todo:
        print(f"Nothing to do: {host} already matches the plan.")
        return 0
    if not a.yes and not _confirmed(f"Apply {len(todo)} step(s) on {host}? Type 'yes': "):
        print("Nothing was changed.")
        return 1
    run_id = time.strftime("%Y%m%dT%H%M%S") + "-" + secrets.token_hex(2)
    lock_site = getattr(a, "site_path", None) or (state / "journal.jsonl")
    try:
        with host_lock(state, lock_site, host):
            print("Downloading and installing can take ten minutes or more.")
            res = apply(plan, a.plan_hash, target, journal, run_id, host=host, starting=lambda step: print(f"  {step.id} ...", flush=True))
    except (StepError, OSError) as e:
        print(f"onmysayso setup: error: {e}", file=sys.stderr)
        return 2
    print(f"Run {run_id}: done {len(res.done)}, already fine {len(res.skipped)}" + (f", FAILED at {res.failed}" if res.failed else ""))
    for sid in res.done:
        rec = journal.recorded(run_id, sid)
        if rec.get("kind") == "tree":
            receipt = journal.receipt(run_id, sid)
            if not receipt.get("created"):
                old = valid_commit(receipt.get("previous_commit"))
                new = (rec.get("params") or {}).get("commit", "")
                print(f"  {sid}: updated from {old or 'unknown commit'} to {new}")
    if res.failed:
        if res.why:
            print(f"  {res.why}")
        updates = changed_in_place(journal, run_id)
        if updates:
            print("When that is put right, plan and apply again: what is done is not done twice.")
            print("The new program files are still on the host, so the service may not run until you go back or install again; rolling back this run would be refused.")
            _print_go_back(updates, journal, host)
            return 1
        print("When that is put right, plan and apply again: what is done is not done twice. Or undo this run with:")
        print("  " + shlex.join([*_program(a), a.command, "rollback", *([a.repair, "--component", a.component] if a.command == "repair" else []),
                                 "--site", str(a.site_path.resolve()),
                                 "--host", host.split("@", 1)[0],
                                 *(["--root", str(Path(a.root).resolve())] if a.root else []),
                                 *(["--destdir", str(Path(a.destdir).resolve())] if a.destdir else []),
                                 run_id]))
        return 1
    doctor_cmd = shlex.join([str(Path(sys.executable).with_name("onmysayso")), "doctor",
                             "--site", str(a.site_path.resolve()),
                             *(["--root", str(Path(a.root).resolve())] if a.root else [])])
    print(f"To check that everything is running properly: {doctor_cmd}")
    return 0
