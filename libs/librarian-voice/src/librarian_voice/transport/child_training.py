"""Parent-guided collection of child speech during an ordinary voice call."""

from __future__ import annotations

import re

from librarian_voice.speakerid.policy import Tier
from librarian_voice.transport.raw_audio import CallAudioLog, RawAudioCapture

PROMPTS = (
    "Can you say your name?",
    "Can you say, stop?",
    "Can you say, turn on the light?",
    "Can you ask me a question?",
    "Can you tell me what you want to do?",
)


class ChildTraining:
    def __init__(self, call: CallAudioLog) -> None:
        self.call = call
        self.owner: str | None = None
        self.child: str | None = None
        self.step = 0
        self.phase = "idle"
        self.last_file: str | None = None
        self.last_transcript = ""

    def reset_if_owner(self, identity: str) -> None:
        """The speaker who started a session left the call: end it so nobody else is stuck behind it."""
        if self.phase != "idle" and identity == self.owner:
            self.call.event("training_stop", child=self.child, step=self.step, reason="owner_left")
            self.phase = "idle"
            self.owner = self.child = None

    def handle(self, identity: str, tier: Tier, text: str, pcm: bytes) -> str | None:
        said = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
        if said in ("stop child training", "end child training", "cancel child training"):
            if self.phase == "idle":
                return "Child training is not active."
            self.call.event("training_stop", child=self.child, step=self.step)
            self.phase = "idle"
            self.owner = self.child = None
            return "Child training stopped."
        if self.phase == "idle":
            if said not in ("start child training", "start voice training", "train a child s voice"):
                return None
            if tier != Tier.ADULT:
                return "An adult account is needed to start child training."
            self.owner, self.phase = identity, "name"
            return "Which child are we recording? Please say their first name."
        if identity != self.owner:
            # Noise or silence from another microphone is not an utterance; it must not be answered.
            return "Please use the same microphone for this training session." if said else None
        if self.phase == "name":
            if not said or len(said.split()) > 3:
                return "Please say the child's first name again, or say stop child training."
            self.child, self.phase = said, "name_confirm"
            return f"Did I hear {said}? Please say yes or no."
        if self.phase == "name_confirm":
            if said == "no":
                self.phase = "name"
                return "Please say the child's first name again."
            if said != "yes":
                return "Please say yes or no."
            self.step, self.phase = 0, "child"
            self.call.event("training_start", child=self.child, account=identity)
            return ("We will record a few short attempts. After each one, an adult can say yes, "
                    "no, or unclear. It is fine if the child does not want to repeat. " + PROMPTS[0])
        if self.phase == "child":
            if said == "skip":
                self.call.event("training_skipped", child=self.child, step=self.step)
                return self._next()
            try:
                clip = RawAudioCapture(str(self.call.path), "training-utterance")
                clip.write(pcm)
                clip.close()
                self.last_file = clip.path.name
            except OSError:
                self.last_file = None  # the attempt is still logged, without its audio
            self.last_transcript = text
            self.call.event("training_attempt", child=self.child, step=self.step,
                            prompt=PROMPTS[self.step], file=self.last_file, transcript=text)
            self.phase = "confirm"
            return ("I heard " + (text if text else "no clear words") +
                    ". Adult, say yes if that matches, no if it does not, or unclear. "
                    "You can also say skip.")
        if self.phase == "correction":
            if not said:
                return "Please say what you think the child said or meant, or say unclear."
            self.call.event("training_correction", child=self.child, step=self.step,
                            file=self.last_file, parent_words=text)
            return self._next()
        if said not in ("yes", "no", "unclear", "skip"):
            return "Adult, please say yes, no, unclear, or skip."
        self.call.event("training_label", child=self.child, step=self.step, file=self.last_file,
                        response=said)
        if said == "no":
            self.phase = "correction"
            return "Please say what you think the child said or meant. Say unclear if you are unsure."
        return self._next()

    def _next(self) -> str:
        self.step += 1
        if self.step == len(PROMPTS):
            self.phase = "idle"
            self.owner = self.child = None
            return "Thanks. The recording is complete. We will review it before changing recognition."
        self.phase = "child"
        return PROMPTS[self.step]
