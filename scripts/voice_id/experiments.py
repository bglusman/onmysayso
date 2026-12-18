"""Voice-id experiments on the synthetic family. Reads RUN/emb/<model>.npz (embed_all.py); writes RUN/results.json
and RUN/results.md. Run: PYTHONPATH=libs/librarian-voice/src python3 scripts/voice_id/experiments.py [model ...]"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import augment  # noqa: E402
from family import RUN  # noqa: E402

from librarian_voice.speakerid.evaluation import Trial, by_tag, calibrate, eer, metrics  # noqa: E402
from librarian_voice.speakerid.policy import Policy, ProfileStore, Role  # noqa: E402

ROLES = {"adult1": Role.ADULT, "adult2": Role.ADULT, "child1": Role.CHILD, "child2": Role.CHILD, "teen": Role.TEEN}
# These trials give every non-household speaker Trial(None, None): there are no unenrolled-child trials, so the
# calibrate() cap on an unenrolled child reaching the adult tier is switched off here, explicitly, and every result says so.
UNENROLLED_CHILD_CAVEAT = ("caveat: calibrated WITHOUT the unenrolled-child-as-adult cap (no unenrolled-child trials in "
                           "this corpus) and as a best effort when no policy meets the caps (allow_unmet_caps); the shipped policy "
                           "calibration must include those trials and must not use either opt-out")

LIGHT = {"clean", "far_field", "tv_10db", "living_room", *augment.CROPS}
ENROLLED = list(ROLES)
SIZES = (10, 30, 120)
DRAWS = 3
COLS = ["child_as_adult", "raw_child_as_adult", "child_as_other_child", "child_unknown", "child_correct",
        "adult_restricted", "adult_correct", "teen_as_adult", "guest_as_member"]


def bucket(d: float) -> str:
    return "<1s" if d < 1 else ("1-2s" if d < 2 else "2-4s")


class Data:
    def __init__(self, model: str) -> None:
        # "<model>_light" = reduced conditions; "<model>@light" = the full file restricted to the light conditions
        base, _, sub = model.partition("@")
        z = np.load(RUN / "emb" / f"{base}.npz")
        keep = (lambda k: k.split("|")[3] in LIGHT) if sub == "light" else (lambda k: True)
        idx = [i for i, k in enumerate(z["keys"]) if keep(str(k))]
        self.vec = {str(z["keys"][i]): z["vecs"][i] for i in idx}
        self.dur = {str(z["keys"][i]): float(z["durs"][i]) for i in idx}
        self.ms = z["ms"]
        self.keys = [str(z["keys"][i]) for i in idx]

    def enroll_store(self, seconds: float, draw: int) -> tuple[ProfileStore, dict[str, float]]:
        st, got = ProfileStore(), {}
        for spk in ENROLLED:
            ks = [k for k in self.keys if k.startswith(f"{spk}|enroll|")]
            np.random.default_rng(draw).shuffle(ks)
            use, tot = [], 0.0
            for k in ks:
                if tot >= seconds:
                    break
                use.append(self.vec[k])
                tot += self.dur[k]
            st.enroll(spk, ROLES[spk], use)
            got[spk] = round(tot, 1)
        return st, got

    def trials(self, st: ProfileStore, parity: int | None = None, crops: bool = False) -> list[Trial]:
        out = []
        for k in self.keys:
            spk, split, i, cond = k.split("|")
            if split != "test" or (parity is not None and int(i) % 2 != parity):
                continue
            if cond.startswith("crop_") and not crops:
                continue
            d = self.dur[k]
            tags = (cond, bucket(d)) if cond == "clean" or (cond.startswith("crop_") and not cond.endswith("tv10")) \
                else (cond,)
            out.append(Trial(spk if spk in ROLES else None, ROLES.get(spk), st.scores(self.vec[k]), d, tags))
        return out


def fmt(v) -> str:
    return "-" if v is None else f"{100 * v:.1f}%"


def table(rows: dict[str, dict], cols=COLS, n_col: str | None = None) -> str:
    h = "| | " + " | ".join(cols) + " |\n|---|" + "---:|" * len(cols) + "\n"
    return h + "\n".join(f"| {k} | " + " | ".join(fmt(m[c]) for c in cols) + " |" for k, m in rows.items()) + "\n"


def avg(ms: list[dict]) -> dict:
    return {c: (None if all(m[c] is None for m in ms) else float(np.mean([m[c] for m in ms if m[c] is not None])))
            for c in ms[0] if not c.startswith("n_")}


def run_model(model: str, md: list[str], out: dict, full: bool) -> None:
    D = Data(model)
    lat = float(np.mean(D.ms))
    out[model] = {"embed_ms_mean": lat, "embed_ms_p95": float(np.percentile(D.ms, 95)),
                  "caveats": [UNENROLLED_CHILD_CAVEAT]}
    md.append(f"_{UNENROLLED_CHILD_CAVEAT}_\n")
    # E1: enrollment size (policy calibrated per draw on even utterances, scored on odd ones)
    e1 = {}
    pols30 = []
    for size in SIZES:
        ms = []
        for d in range(DRAWS):
            st, got = D.enroll_store(size, d)
            pol = calibrate(D.trials(st, 0, crops=True), st.roles, max_unenrolled_child_as_adult=None, allow_unmet_caps=True)
            if size == 30:
                pols30.append((st, pol))
            ms.append(metrics(D.trials(st, 1), st.roles, pol))  # natural conditions only
        e1[f"{size}s enrol"] = avg(ms)
    out[model]["enrol_size"] = e1
    md.append(f"#### {model}: enrolment size (calibrated policy, odd utterances, all conditions, {DRAWS} draws)\n")
    md.append(table(e1))
    if not full:
        return
    # fixed enrolment (30 s, draw 0) for the rest
    st, pol = pols30[0]
    odd, even = D.trials(st, 1, crops=True), D.trials(st, 0, crops=True)
    pol_short = calibrate(even, st.roles, min_seconds=1.0, short_bonus=0.05, max_unenrolled_child_as_adult=None, allow_unmet_caps=True)
    argmax = Policy(-1.0, 0.0)
    variants = {"argmax (no policy)": argmax, "calibrated": pol, "calibrated + min 1 s": pol_short}
    out[model]["policies"] = {"calibrated": pol.__dict__, "short": pol_short.__dict__}
    md.append(f"#### {model}: 30 s enrolment, policy variants (all conditions incl. crops, odd utterances; threshold "
              f"{pol.threshold:.3f}, margin {pol.margin}; short variant {pol_short.threshold:.3f}/{pol_short.margin})\n")
    md.append(table({k: metrics(odd, st.roles, p) for k, p in variants.items()}))
    for name, p in (("calibrated", pol), ("calibrated + min 1 s", pol_short)):
        bt = by_tag(odd, st.roles, p)
        out[model][f"by_tag_{name}"] = bt
        for group, tags in (("test length (clean speech, natural and cropped)", ["<1s", "1-2s", "2-4s"]),
                            ("condition", augment.CONDITIONS)):
            md.append(f"#### {model}: by {group}, {name}\n")
            md.append(table({t: bt[t] for t in tags if t in bt}))
    # fallback behaviour: adults and children restricted share on short / noisy clips
    # EER (pairwise, per true-speaker group; genuine = own profile score, impostor = other enrolled profiles)
    e = {}
    for grp, role in (("child", Role.CHILD), ("adult", Role.ADULT), ("teen", Role.TEEN)):
        for cname, conds in (("clean", {"clean"}), ("all", None)):
            g, im = [], []
            for t in odd:
                if t.role != role or (conds and t.tags[0] not in conds):
                    continue
                for p, s in t.scores.items():
                    (g if p == t.speaker else im).append(s)
            e[f"{grp}/{cname}"] = round(eer(np.array(g), np.array(im)), 4)
    out[model]["eer"] = e
    md.append(f"#### {model}: EER (enrolled-profile scores, 30 s enrolment): {e}\n")


def main(models: list[str]) -> None:
    out: dict = {}
    md: list[str] = ["# voice-id synthetic results (auto-generated)\n"]
    for i, m in enumerate(models):
        run_model(m, md, out, full=True)
    (RUN / "results.json").write_text(json.dumps(out, indent=1))
    (RUN / "results.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1:] or ["redimnet2_b3"])
