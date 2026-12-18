"""Open-set check: calibrate the guest cap on clean speech only vs pooled over all conditions (30 s enrolment)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from experiments import COLS, UNENROLLED_CHILD_CAVEAT, Data, table  # noqa: E402

from librarian_voice.speakerid.evaluation import calibrate, metrics  # noqa: E402

model = sys.argv[1] if len(sys.argv) > 1 else "redimnet2_b3"
D = Data(model)
st, _ = D.enroll_store(30, 0)
clean = lambda ts: [t for t in ts if t.tags[0] == "clean"]  # noqa: E731
even, odd = D.trials(st, 0, crops=True), D.trials(st, 1, crops=True)
rows = {}
for name, cal in (("pooled calibration", even), ("clean-only calibration", clean(even))):
    p = calibrate(cal, st.roles, max_guest_as_member=0.05, max_unenrolled_child_as_adult=None, allow_unmet_caps=True)
    rows[f"{name} (thr {p.threshold:.2f}) on clean"] = metrics(clean(odd), st.roles, p)
    rows[f"{name} on all conditions"] = metrics(odd, st.roles, p)
print(table(rows, COLS))
print(UNENROLLED_CHILD_CAVEAT)
