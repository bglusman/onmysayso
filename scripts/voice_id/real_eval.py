"""Enrol from the first N seconds of each person's clips and score the rest; report the same metrics as the
synthetic experiments. For the collection in docs/voice-id-collection-protocol.md.

    <root>/<label>/*.wav        one folder per person, pseudonymous label, clips in recording order
    <root>/roles.toml           [speakers]  label = "adult" | "teen" | "child" | "guest"   (guest is never enrolled)

Run (outside the repo tree; audio never leaves the machine, nothing is printed per clip):
    PYTHONPATH=libs/librarian-voice/src ~/onmysayso-data/venv-speech/bin/python scripts/voice_id/real_eval.py ROOT \
        --model redimnet2_b3 --enroll-seconds 30 [--enroll-root DIR] [--policy-json results.json]

``--enroll-root``: enrol from DIR/<label>/*.wav instead (synthetic clones of the same people), but still score the
held-out real clips of ROOT; this is the "does synthetic enrolment predict real" comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).parent))
from experiments import COLS, bucket, table  # noqa: E402

from librarian_voice.speakerid.evaluation import Trial, by_tag, metrics  # noqa: E402
from librarian_voice.speakerid.policy import Policy, ProfileStore, Role  # noqa: E402

SR = 16000
CHUNK_S = 4.0  # long recordings are cut into windows of at most this length (an utterance-sized unit)


def read16k(p: Path) -> np.ndarray:
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return soxr.resample(x, sr, SR) if sr != SR else x


def chunks(x: np.ndarray, max_s: float = CHUNK_S) -> list[np.ndarray]:
    n = int(max_s * SR)
    return [x[i : i + n] for i in range(0, len(x), n) if len(x[i : i + n]) >= 0.5 * SR]


def load_roles(root: Path) -> dict[str, str]:
    return tomllib.loads((root / "roles.toml").read_text())["speakers"]


def clips(d: Path) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for p in sorted(d.glob("*.wav")):
        out += chunks(read16k(p))
    return out


def split_enrol(cl: list[np.ndarray], seconds: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    tot, i = 0.0, 0
    while i < len(cl) and tot < seconds:
        tot += len(cl[i]) / SR
        i += 1
    return cl[:i], cl[i:]


def evaluate(root: Path, embed, enroll_seconds: float, enroll_root: Path | None, policy: Policy) -> dict:
    roles_s = load_roles(root)
    enrolled = {k: Role(v) for k, v in roles_s.items() if v != "guest"}
    st = ProfileStore()
    held: dict[str, list[np.ndarray]] = {}
    enrol_got: dict[str, float] = {}
    for label in roles_s:
        real = clips(root / label)
        if label in enrolled:
            src = clips(enroll_root / label) if enroll_root else real
            use, rest = split_enrol(src, enroll_seconds)
            if not use:
                raise SystemExit(f"{label}: no clips to enrol from")
            st.enroll(label, enrolled[label], [embed(c) for c in use])
            enrol_got[label] = round(sum(len(c) for c in use) / SR, 1)
            # held-out real clips: when enrolling from the same recordings, skip the ones used.
            held[label] = split_enrol(real, enroll_seconds)[1] if enroll_root is None else real
        else:
            held[label] = real
    trials = []
    for label, cl in held.items():
        for c in cl:
            d = len(c) / SR
            trials.append(Trial(label if label in enrolled else None, enrolled.get(label),
                                st.scores(embed(c)), d, ("all", bucket(d))))
    res = {"enrol_seconds": enrol_got, "n_trials": len(trials)}
    for name, p in (("argmax", Policy(-1.0, 0.0)), ("policy", policy)):
        res[name] = metrics(trials, st.roles, p)
        res[f"{name}_by_length"] = by_tag(trials, st.roles, p)
    return res


def upper95(events: int, n: int) -> str:
    """Rule of three for zero events, else normal approximation: how bad could the true rate be."""
    if n == 0:
        return "n/a"
    return f"{100 * 3 / n:.1f}%" if events == 0 else f"{100 * min(1, events / n + 1.96 * np.sqrt(events / n * (1 - events / n) / n)):.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--model", default="redimnet2_b3")
    ap.add_argument("--enroll-seconds", type=float, default=30.0)
    ap.add_argument("--enroll-root", type=Path)
    ap.add_argument("--policy-json", type=Path, help="results.json from experiments.py; uses its calibrated policy")
    ap.add_argument("--uncalibrated", action="store_true", help="use a placeholder policy (0.5/0.05); numbers do not test the recommendation")
    ap.add_argument("--out", type=Path, help="write the metrics JSON here (outside the repo)")
    a = ap.parse_args()
    from librarian_voice.speakerid.embedders import load_embedder

    pol = Policy(0.5, 0.05, 1.0)
    if not a.policy_json and not a.uncalibrated:
        raise SystemExit("pass --policy-json (results.json of experiments.py) or --uncalibrated")
    if a.policy_json:
        pol = Policy(**json.loads(a.policy_json.read_text())[a.model]["policies"]["short"])
    res = evaluate(a.root.expanduser(), load_embedder(a.model), a.enroll_seconds,
                   a.enroll_root.expanduser() if a.enroll_root else None, pol)
    print(f"model {a.model}, enrol {a.enroll_seconds}s from {'synthetic clones' if a.enroll_root else 'real clips'}; "
          f"{res['n_trials']} held-out clips; enrolled seconds {res['enrol_seconds']}")
    print(table({"argmax": res["argmax"], f"policy {pol.threshold:.2f}/{pol.margin}": res["policy"]}, COLS))
    m = res["policy"]
    print(f"child_as_adult: {m['child_as_adult']} over {m['n_child']} child clips; "
          f"95% upper bound {upper95(round((m['child_as_adult'] or 0) * m['n_child']), m['n_child'])}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
