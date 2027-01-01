"""Push-to-talk voice assistant demo (terminal, bare metal).

    ~/onmysayso-data/venv-speech/bin/python -m ptt_demo [flags]            # live: hold SPACE to talk
    ~/onmysayso-data/venv-speech/bin/python -m ptt_demo --wav a.wav b.wav --dry-audio --ha-dry-run   # files only

See apps/ptt-demo/README.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from onmysayso_voice.fx import PRESETS as FX_PRESETS
from onmysayso_tools.ha import HaClient
from ptt_demo.keys import HoldDetector, macos_repeat_windows
from ptt_demo.pipeline import Assistant, Components
from onmysayso_router.hedged import HedgedRouter
from onmysayso_voice.voices import (
    DEFAULT_PACKS,
    USER_CHOICES,
    VoiceProfile,
    load_book,
)

DEFAULT_BOOK = Path(__file__).with_name("voices.toml")  # the household voice book (app config)
DEFAULT_CONFIG = Path(__file__).with_name("config.toml")  # memory, privacy and guest settings

log = logging.getLogger("ptt_demo")
SR = 16000


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="ptt_demo", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--engine", choices=["cascade", "gemini-live"], default="cascade")
    ap.add_argument("--stt", choices=["local", "gemini"], default="local")
    ap.add_argument("--stt-size", choices=["1.7b", "0.6b"], default="1.7b")
    ap.add_argument("--router", choices=["local", "hosted", "hedged"], default="hedged")
    ap.add_argument("--router-timeout", type=float, default=1.5, help="hedged: seconds to wait for hosted Jev")
    ap.add_argument("--local-router-model", default="Qwen4-35B-A3B-4bit",
                    help="local router model (default Qwen 4 on the main model server)")
    ap.add_argument("--local-router-base", default=os.environ.get("STUDIO_LLM_URL", "http://127.0.0.1:18090"),
                    help="OpenAI-compatible router server; empty string = use --local-router-model on Ollama on this computer")
    ap.add_argument("--local-router-fallback-model", default="llama3.2:3b",
                    help="Ollama router on this computer (dev-only) used when both model servers are unreachable ('' = no fallback)")
    ap.add_argument("--llm", choices=["hosted", "local"], default="hosted")
    ap.add_argument("--llm-model", default="claude-haiku-5-5", help="OpenCode Go chat model")
    ap.add_argument("--local-llm-model", default="Qwen4-35B-A3B-4bit",
                    help="local LLM (default Qwen 4 on the main model server)")
    ap.add_argument("--local-llm-base", default=os.environ.get("STUDIO_LLM_URL", "http://127.0.0.1:18090"),
                    help="OpenAI-compatible server (local oMLX) or Ollama (:11434); key from OMLX_API_KEY")
    ap.add_argument("--studio-b-base", default=os.environ.get("STUDIO_B_LLM_URL", ""),
                    help="the second model server, the first fallback for the local LLM and router when reachable ('' = skip)")
    ap.add_argument("--studio-b-model", default="Qwen4-35B-A3B-oQ4e-mtp", help="model id on the second model server")
    ap.add_argument("--local-llm-fallback-model", default="qwen3.8:27b-q4_K_M",
                    help="Ollama LLM on this computer (dev-only) used when both model servers are unreachable ('' = no fallback)")
    ap.add_argument("--user", default=None,
                    help="pick this user's response voice from --voices (unknown users get the household default)")
    ap.add_argument("--voices", type=Path, default=DEFAULT_BOOK, help="voice book TOML (default apps/ptt-demo/src/ptt_demo/voices.toml)")
    ap.add_argument("--voice-packs", type=Path, default=DEFAULT_PACKS,
                    help="voice pack dir: <dir>/<name>/{profile.toml,reference.wav}")
    ap.add_argument("--tts", choices=list(USER_CHOICES), default=None,
                    help="override the profile's backend (household default: chatterbox-turbo); see README")
    ap.add_argument("--voice", default=None, help="preset voice (qwen3: ryan, aiden, serena, vivian...; "
                    "hosted: rachel, cedar, Kore...)")
    ap.add_argument("--voice-ref", type=Path, default=None,
                    help="clone this consented reference wav (~10 s; local backends only)")
    ap.add_argument("--voice-ref-text", default=None, help="exact transcript of --voice-ref (needed by ming, breeze)")
    ap.add_argument("--voice-fx", choices=list(FX_PRESETS), default=None, help="effects chain on the reply voice")
    ap.add_argument("--personal-use", action="store_true",
                    help="allow personal-use-only voices (breeze-tts-2, non-commercial licence)")
    ap.add_argument("--tts-style", default=None,
                    help="Qwen3-TTS / openai / gemini instruct: 'warm', 'narration', 'none', or free text")
    ap.add_argument("--tts-model", default=None, help="hosted TTS model override (e.g. eleven_v4_turbo)")
    ap.add_argument("--tts-exaggeration", type=float, default=None, help="chatterbox emotion exaggeration 0-1")
    ap.add_argument("--dry-audio", nargs="?", const=str(Path.home() / "onmysayso-data/runs/ptt/replies"), default=None,
                    metavar="DIR", help="write reply wavs to DIR instead of playing them")
    ap.add_argument("--ha-dry-run", action="store_true", default=True, help="log HA calls, send nothing (default)")
    ap.add_argument("--ha-real", action="store_true", help="REALLY switch the allowlisted office light")
    ap.add_argument("--key", default=" ", help="push-to-talk key (default space)")
    ap.add_argument("--toggle", action="store_true", help="press once to start, once to stop (no hold)")
    ap.add_argument("--wav", nargs="+", type=Path, help="run these 16 kHz wavs as turns instead of the mic")
    ap.add_argument("--wait-timers", type=float, default=0.0, help="after --wav turns, wait this long for timers")
    ap.add_argument("--timer-scale", type=float, default=1.0, help=argparse.SUPPRESS)
    ap.add_argument("--json-out", type=Path, help="append one JSON line per turn")
    hf = ap.add_argument_group("hands-free (README: Hands-free)")
    hf.add_argument("--hands-free", action="store_true", help="always-on 'Librarian' wake word instead of a key")
    hf.add_argument("--trailing-silence-ms", type=float, default=500.0, help="end of turn after this much silence")
    hf.add_argument("--wait-mid-sentence", action="store_true",
                    help="at end of turn, if the words so far end mid-sentence ('...for', 'and'), wait longer")
    hf.add_argument("--mid-sentence-extra-ms", type=float, default=700.0)
    hf.add_argument("--turn", choices=["vad", "duplexjev"], default="vad",
                    help="duplexjev: ask DuplexJev on a GPU machine (ssh -L 8771:127.0.0.1:8771) whether the user finished")
    hf.add_argument("--echo-tail-ms", type=float, default=300.0, help="ignore the mic this long after speaking")
    hf.add_argument("--ring-s", type=float, default=2.0, help="pre-trigger in-memory ring buffer (holds the wake)")
    hf.add_argument("--wake-score", type=float, default=2.0, help="KWS keyword boost")
    hf.add_argument("--wake-threshold", type=float, default=0.15, help="KWS trigger threshold (higher = stricter)")
    em = ap.add_argument_group("emphasis (shadow only; never changes routing)")
    em.add_argument("--emphasis", choices=["prosody", "duplexjev", "off"], default="prosody",
                    help="shadow stress scorer; duplexjev asks a GPU machine (ssh -L 8771:127.0.0.1:8771)")
    em.add_argument("--no-emph-learn", dest="emph_learn", action="store_false",
                    help="do not learn from ordinary mentions and repair turns (needs --user)")
    em.add_argument("--teach", action="store_true", help="teach emphasis per skill keyword for --user, then exit")
    em.add_argument("--teach-keywords", nargs="+", default=None, help="subset: timer recipe light weather")
    ag = ap.add_argument_group("agent and memory (README: Agent)")
    ag.add_argument("--no-agent", dest="agent", action="store_false",
                    help="plain chat for non-skill turns instead of the tool-enabled agent")
    ag.add_argument("--config", type=Path, default=None, help="demo config TOML (default apps/ptt-demo/src/ptt_demo/config.toml)")
    ag.add_argument("--memory", default=None,
                    help="memory backend: log | none | package.module:factory (overrides [memory] backend)")
    ag.add_argument("--device", default=None,
                    help="device profile from [devices.<name>] in --config (default: [devices] default)")
    ag.add_argument("--max-steps", type=int, default=None, help="agent LLM calls per turn (default 4)")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def voice_profile(a: argparse.Namespace) -> VoiceProfile:
    """The --user profile from the voice book, with any explicit CLI voice flags layered on top."""
    from dataclasses import replace
    prof = load_book(a.voices, a.voice_packs).select(a.user)
    over = {k: v for k, v in (("backend", a.tts), ("voice", a.voice), ("reference", a.voice_ref),
                              ("reference_text", a.voice_ref_text), ("style", a.tts_style),
                              ("exaggeration", a.tts_exaggeration), ("fx", a.voice_fx), ("model", a.tts_model))
            if v is not None}
    if a.tts and a.tts != prof.backend:  # a new backend does not inherit the profile's backend-specific fields
        prof = VoiceProfile(personal_use=prof.personal_use)
    if a.voice_ref is not None:
        over.setdefault("voice", None)
    if a.voice is not None:
        over.setdefault("reference", None)
    if a.personal_use:
        over["personal_use"] = True
    return replace(prof, **over).validate()


def build(a: argparse.Namespace) -> Assistant:
    from ptt_demo import backends as b
    ha = HaClient.from_env(dry_run=not a.ha_real)
    print(f"HA: token={'found' if ha.has_token else 'MISSING'} url={ha.url} "
          f"mode={'DRY-RUN' if ha.dry_run else 'REAL'} allowlist={sorted(ha.allowlist)}", flush=True)
    sink = b.WavSink(Path(a.dry_audio)) if a.dry_audio else b.SpeakerSink()
    p = voice_profile(a)
    print(f"voice: user={a.user or '(household default)'} backend={p.backend} voice={p.voice or '-'} "
          f"clone={'yes' if p.is_clone else 'no'} style={p.style or '-'} fx={p.fx or '-'}", flush=True)
    tts = b.make_tts(p.backend, p.voice, p.style, p.exaggeration, p.model, p.reference, p.reference_text, p.fx)
    # Hidden emergency voice: private turns on hosted voices, and any failure before a clause's first audio.
    fb_name, tts_local = b.make_fallback_tts(p.backend, tts[0], p.is_clone)
    voice_kw = {"tts": tts, "tts_local": tts_local, "tts_local_name": fb_name,
                "tts_hosted": p.backend in b.HOSTED_TTS}
    if a.engine == "gemini-live":
        return Assistant(Components(stt=lambda x: ("", {}), router=HedgedRouter("local", None, None), llm=None,
                                    local_llm=None, sink=sink, ha=ha, **voice_kw,
                                    timer_scale=a.timer_scale))
    local_stt = None
    if a.stt == "gemini":
        stt = b.make_gemini_stt()
        try:
            local_stt = b.make_local_stt(a.stt_size)
        except Exception as e:  # noqa: BLE001 - fallback stage, error logged
            print(f"local STT fallback unavailable: {e}", flush=True)
    else:
        stt = b.make_local_stt(a.stt_size)
    hosted_router = None
    if a.router != "local":
        try:
            hosted_router = b.make_hosted_router()
        except Exception as e:  # noqa: BLE001 - fallback stage, error logged
            print(f"hosted router unavailable, using local only: {type(e).__name__}: {e}", flush=True)
    backup = (a.studio_b_base, a.studio_b_model) if a.studio_b_base else None
    local_router = b.make_local_router(a.local_router_model, a.local_router_base or None,
                                       a.local_router_fallback_model or None, backup=backup)
    local_llm = b.make_local_llm(a.local_llm_model, a.local_llm_base, a.local_llm_fallback_model or None,
                                 backup=backup)
    llm = None
    if a.llm == "hosted":
        try:
            llm = b.HostedLLM(a.llm_model)
        except Exception as e:  # noqa: BLE001 - fallback stage, error logged
            print(f"hosted LLM unavailable, using local: {e}", flush=True)
    return Assistant(Components(stt=stt, stt_fallback=local_stt, stt_hosted=a.stt == "gemini",
                                router=HedgedRouter(a.router, hosted_router, local_router, a.router_timeout),
                                llm=llm, local_llm=local_llm, sink=sink, ha=ha, **voice_kw,
                                timer_scale=a.timer_scale, **agent_kw(a)))


def agent_kw(a: argparse.Namespace) -> dict:
    """Tool-calling clients and memory for the general agent (none with --no-agent)."""
    from onmysayso_memory.memory import (
        GUEST,
        known_users,
        load_config,
        make_memory,
        privacy_from_config,
    )
    from onmysayso_tools.tools import search_provider
    cfg = load_config(a.config or DEFAULT_CONFIG)
    mem = make_memory(a.memory, cfg)
    steps = a.max_steps or int(cfg.get("agent", {}).get("max_steps", 4))
    known = known_users(cfg) | set(load_book(a.voices, a.voice_packs).users)
    guest = not a.user or a.user.strip().lower() not in known
    user = GUEST if guest else a.user.strip().lower()
    privacy = privacy_from_config(cfg, None if guest else user, a.device)
    g = cfg.get("guest", {})
    markers = (str(g.get("first_marker", "Guest mode, I won't remember this.")), str(g.get("marker", "Guest mode:")))
    print(f"privacy: device={privacy.device or '-'} device_mode={privacy.device_mode} user_mode={privacy.user_mode}"
          + (f" GUEST ({'no --user' if not a.user else f'unknown user {a.user!r}'}): nothing is stored"
             if guest else ""), flush=True)
    child = not guest and bool(cfg.get("users", {}).get(user, {}).get("child", False))
    common = {"memory": mem, "user": user, "privacy": privacy, "guest": guest, "child": child,
              "guest_markers": markers}
    if not a.agent:
        print(f"agent: off (plain chat); memory={mem.name}", flush=True)
        return common
    from onmysayso_tools.agent import GoToolChat, make_local_tool_chat
    hosted = None
    if a.llm == "hosted":
        try:
            hosted = GoToolChat(a.llm_model)
        except Exception as e:  # noqa: BLE001 - fallback stage, error logged
            print(f"hosted agent LLM unavailable, using local: {type(e).__name__}: {e}", flush=True)
    local = make_local_tool_chat(a.local_llm_model, a.local_llm_base, a.local_llm_fallback_model or None,
                                 backup=(a.studio_b_base, a.studio_b_model) if a.studio_b_base else None)
    print(f"agent: hosted={getattr(hosted, 'name', '-')} local={local.name} max_steps={steps} "
          f"memory={mem.name} user={user} web_search={search_provider()}", flush=True)
    return {"agent_hosted": hosted, "agent_local": local, "max_steps": steps, **common}


def warm(asst: Assistant, a: argparse.Namespace) -> None:
    """Load and warm STT and TTS once so the first turn is not a cold start (output discarded)."""
    t0 = time.perf_counter()
    for voice in filter(None, (asst.c.tts, asst.c.tts_local)):
        for _ in voice[1]("Ready."):
            pass
    if a.engine == "cascade":
        try:
            asst.c.stt(np.zeros(SR, np.float32))
        except Exception as e:  # noqa: BLE001 - fallback stage, error logged
            print(f"STT warm-up failed: {e}", flush=True)
        # Load the local router and local LLM into memory now (Ollama cold loads cost 2-12 s on the first turn).
        for name, fn in (("local router", lambda: asst.c.router.local and asst.c.router.local.route("warm up")),
                         ("local LLM", lambda: asst.c.local_llm and next(iter(asst.c.local_llm.stream("Say ok."))))):
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - fallback stage, error logged
                print(f"{name} warm-up failed: {type(e).__name__}: {e}", flush=True)
    print(f"warm-up {time.perf_counter() - t0:.1f}s", flush=True)


def add_emphasis(asst: Assistant, a: argparse.Namespace) -> None:
    """Shadow emphasis scorer and the user's calibration (guests: none, always untrained)."""
    if a.emphasis == "off" or a.engine != "cascade":
        return
    from onmysayso_voice.emphasis import EmphasisScorer, UserCalibration
    asst.c.emphasis = EmphasisScorer(a.emphasis)
    # The RESOLVED user (asst.c.user), never the raw --user: an unknown name is a guest, and guests get no
    # calibration, no learning and no emphasis.jsonl.
    known = not asst.c.guest
    asst.c.calibration = UserCalibration.load(asst.c.user) if known else None
    asst.c.emph_learn = a.emph_learn and known
    asst.c.emph_log = Path.home() / "onmysayso-data" / "runs" / "ptt" / "emphasis.jsonl" if known else None
    if asst.c.emph_log is not None:
        asst.c.emph_log.parent.mkdir(parents=True, exist_ok=True)
    st = ({k: asst.c.calibration.state(k) for k in ("timer", "recipe", "light", "weather")}
          if known and asst.c.calibration is not None else "guest")
    print(f"emphasis: shadow {a.emphasis} user={asst.c.user if known else 'guest'} calibration={st}", flush=True)


def run_turn(asst: Assistant, a: argparse.Namespace, audio: np.ndarray, tag: str, t_release: float) -> None:
    if a.engine == "gemini-live":
        from ptt_demo.live import live_turn
        t = live_turn(asst, audio, tag, t_release)
    else:
        t = asst.turn(audio, tag, t_release)
    if a.json_out:
        with a.json_out.open("a") as f:
            f.write(json.dumps({"engine": a.engine, **t.as_dict()}, default=str) + "\n")


def run_wavs(asst: Assistant, a: argparse.Namespace) -> None:
    import soundfile as sf
    import soxr
    for p in a.wav:
        x, sr = sf.read(p, dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        if sr != SR:
            x = soxr.resample(x, sr, SR)
        run_turn(asst, a, x, p.stem, time.perf_counter())  # "key release" = whole clip available
    if a.wait_timers and asst.timers.pending:
        print(f"waiting up to {a.wait_timers}s for {asst.timers.pending} timer(s)...", flush=True)
        asst.timers.wait(a.wait_timers)


def _defaults_int(key: str) -> int | None:
    try:
        return int(subprocess.run(["defaults", "read", "-g", key], capture_output=True, text=True, check=False).stdout)
    except ValueError:
        return None


def run_mic(asst: Assistant, a: argparse.Namespace) -> None:
    """Mic opens ONLY while the key is held (or between the two toggle presses)."""
    import termios
    import tty

    import sounddevice as sd
    key = a.key
    initial_s, repeat_s = macos_repeat_windows(_defaults_int("InitialKeyRepeat"), _defaults_int("KeyRepeat"))
    det = HoldDetector(initial_s, repeat_s)
    label = "SPACE" if key == " " else repr(key)
    how = f"Press {label} to start and again to stop" if a.toggle else f"Hold {label} to talk, release to send"
    print(f"{how}. q to quit.", flush=True)
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    frames: list[np.ndarray] = []
    stream = None
    n = 0

    def cb(indata, _frames, _t, status):
        frames.append(indata[:, 0].copy())

    def start() -> None:
        nonlocal stream
        frames.clear()
        stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=cb)
        stream.start()
        print("  [recording...]", end="", flush=True)

    def stop() -> np.ndarray:
        nonlocal stream
        assert stream is not None
        stream.stop()
        stream.close()
        stream = None
        print(" [sent]", flush=True)
        return np.concatenate(frames) if frames else np.zeros(0, np.float32)

    try:
        tty.setcbreak(fd)
        while True:
            r, _, _ = select.select([sys.stdin], [], [], 0.02)
            now = time.perf_counter()
            ch = os.read(fd, 1).decode(errors="ignore") if r else None
            if ch == "q" and stream is None:
                break
            released = False
            if a.toggle:
                if ch == key:
                    if stream is None:
                        start()
                    else:
                        released = True
            else:
                if ch == key and det.key(now) == "press":
                    start()
                if det.tick(now) == "release":
                    released = True
            if released and stream is not None:
                audio = stop()
                t_release = time.perf_counter()
                if not a.toggle:
                    # Trim the release-detection window (audio recorded after the key actually came up).
                    audio = audio[: max(0, len(audio) - int((repeat_s if det.repeats else initial_s) * SR))]
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
                n += 1
                if len(audio) < int(0.2 * SR):
                    print("  (too short, ignored)", flush=True)
                else:
                    run_turn(asst, a, audio, f"turn{n:02d}", t_release)
                tty.setcbreak(fd)
                termios.tcflush(fd, termios.TCIFLUSH)  # drop key repeats queued during the turn
    finally:
        if stream is not None:
            stream.close()
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        asst.timers.cancel_all()


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.teach:
        from ptt_demo.teach import run as teach
        teach(a)
        return 0
    if a.hands_free and a.engine != "cascade":
        print("--hands-free needs --engine cascade", file=sys.stderr)
        return 2
    asst = build(a)
    add_emphasis(asst, a)
    warm(asst, a)
    if a.hands_free:
        from ptt_demo import handsfree_run
        if a.wav:
            handsfree_run.run_files(asst, a, a.wav)
            if a.wait_timers and asst.timers.pending:
                asst.timers.wait(a.wait_timers)
        else:
            handsfree_run.run_mic(asst, a)
        return 0
    if a.wav:
        run_wavs(asst, a)
    else:
        if a.dry_audio is None and not sys.stdin.isatty():
            print("live mode needs a terminal", file=sys.stderr)
            return 2
        run_mic(asst, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
