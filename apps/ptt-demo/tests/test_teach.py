"""--teach: prompts and feature-only storage (no mic, fake recorder and scorer)."""

import json
from types import SimpleNamespace

import numpy as np

from ptt_demo import teach
from librarian_voice import emphasis


def test_prompts_are_stressed_flat_mention_per_keyword():
    ps = teach.prompts(["timer"])
    assert [p.kind for p in ps] == ["stressed", "flat", "mention"]
    assert "TIMER" in ps[0].text and "TIMER" not in ps[1].text and ps[0].stressed and not ps[2].stressed


class Scorer:
    def features(self, x):
        loud = float(x.max()) > 0.5
        words = ["start", "the", "timer"]
        z = [{"rms": 0.0}, {"rms": 0.0}, {"rms": 1.5 if loud else -0.2, "rf": 1.0 if loud else 0.0}]
        return words, z


def test_teach_run_stores_numbers_only_and_reaches_warming(tmp_path, monkeypatch):
    monkeypatch.setattr(emphasis, "STORE_DIR", tmp_path)
    monkeypatch.setattr(teach.UserCalibration, "load",
                        classmethod(lambda cls, u, store=tmp_path: cls(u, path=tmp_path / f"{u}.json")))
    takes = iter([np.ones(1600, np.float32), np.zeros(1600, np.float32), np.zeros(1600, np.float32)])
    cal = teach.run(SimpleNamespace(user="robin", teach_keywords=["timer"]), recorder=lambda: next(takes),
                    scorer=Scorer())
    assert cal.state("timer") == "warming"
    d = json.loads((tmp_path / "robin.json").read_text())
    k = d["keywords"]["timer"]
    assert len(k["stressed"]) == 1 and len(k["unstressed"]) == 2
    assert k["sources"] == {"teach-stressed": 1, "teach-flat": 1, "teach-mention": 1}
    assert set(k["stressed"][0]) == set(emphasis.CUES)


def test_keyword_not_heard_is_not_stored():
    cal = emphasis.UserCalibration("u")
    p = teach.prompts(["recipe"])[0]
    assert not teach.store_example(cal, p, ["hello"], [{"rms": 1.0}])
    assert cal.keywords == {}
