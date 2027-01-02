"""Saved voices are only compared with sound that went through the same model and front end."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from onmysayso_voice.speakerid.picker import SavedVoices, VoicePicker
from onmysayso_voice.speakerid.policy import ProfileStore, Role, changing

SHERPA, OLD, NEW = "campplus/sherpa", "wespeaker_resnet34/sherpa", "wespeaker_resnet34/fbank-cmn"


def _learnt(path: Path, mark: str) -> None:
    """A child added aloud and an adult, learnt by the model ``mark`` ("": a file from before marks)."""
    store = ProfileStore(reads=mark)
    store.enroll("kim", Role.CHILD, [np.array([1.0, 0.0])])
    store.mark_introduced("kim", by="alex", day="2027-01-01", at=1.0, account="voice-kim-1")
    store.enroll("alex", Role.ADULT, [np.array([0.0, 1.0])])
    store.save(path)


def test_a_voice_made_for_another_model_is_not_compared_and_says_to_learn_again(tmp_path, caplog):
    path = tmp_path / "voices.npz"
    _learnt(path, SHERPA)
    assert ProfileStore.load(path, reads=SHERPA).scores(np.array([1.0, 0.0]))["kim"] > 0.9
    with caplog.at_level(logging.ERROR):
        store = ProfileStore.load(path, reads=NEW)
    assert store.scores(np.array([1.0, 0.0])) == {}
    assert store.ignored == ("alex", "kim")
    assert "2 saved voice(s)" in caplog.text and "Meet NAME" in caplog.text
    assert store.roles["kim"] is Role.CHILD and store.introduced["kim"].account == "voice-kim-1"


def test_a_file_from_before_marks_is_taken_for_campplus_only(tmp_path):
    path = tmp_path / "voices.npz"
    _learnt(path, "")
    assert ProfileStore.load(path, reads=SHERPA).ignored == ()
    assert ProfileStore.load(path, reads=NEW).ignored == ("alex", "kim")
    assert ProfileStore.load(path).ignored == ()  # the admin page compares nothing, and sees everybody


def test_learning_one_person_again_keeps_the_others_until_they_are_learnt(tmp_path):
    path = tmp_path / "voices.npz"
    _learnt(path, OLD)
    with changing(path, reads=NEW) as store:  # the new model's embeddings are of another length
        store.enroll("alex", Role.ADULT, [np.array([0.0, 0.0, 1.0])], add=True)
    now = ProfileStore.load(path, reads=NEW)
    assert now.ignored == ("kim",) and len(now.prints_of("alex")) == 1
    assert now.roles["kim"] is Role.CHILD and now.introduced["kim"].account == "voice-kim-1"
    before = ProfileStore.load(path, reads=OLD)  # what is not learnt again is still as it was
    assert before.ignored == ("alex",) and before.scores(np.array([1.0, 0.0]))["kim"] > 0.9
    assert [len(c) for c in before.clips_of("kim")] == [2]


def test_forgetting_removes_an_ignored_voice_from_the_file(tmp_path):
    path = tmp_path / "voices.npz"
    _learnt(path, OLD)
    with changing(path, reads=NEW) as store:
        store.forget("kim")
    assert set(ProfileStore.load(path).roles) == {"alex"}


def test_a_device_reads_only_the_voices_of_its_model(tmp_path):
    path = tmp_path / "voices.npz"
    _learnt(path, OLD)

    def make(store: ProfileStore, accounts: dict[str, str]) -> VoicePicker:
        return VoicePicker(lambda x: np.array([0.0, 1.0]), store, accounts, "nobody")

    voices = SavedVoices(path, {"alex": "a-alex"}, "nobody", make, reads=NEW)
    assert voices.store.ignored == ("alex", "kim") and voices.store.scores(np.array([0.0, 1.0])) == {}
