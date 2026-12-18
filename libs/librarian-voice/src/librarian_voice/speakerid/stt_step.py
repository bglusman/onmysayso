"""The speaker-ID step that runs beside STT: embed the utterance in windows, decide, record to the ledger FIRST."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from librarian_voice.speakerid import windows as _windows
from librarian_voice.speakerid.access import IdentityMode
from librarian_voice.speakerid.ledger import IdentityLedger
from librarian_voice.speakerid.learn import LearnRecorder
from librarian_voice.speakerid.policy import Decision, Policy, ProfileStore

log = logging.getLogger(__name__)
MODEL_RATE = 16000


@dataclass
class SpeakerIdStep:
    """``embed``: float32 16 kHz mono samples -> vector. Any embedder failure resolves to RESTRICTED, never to a
    guess, and is logged (never swallowed). ``mode`` defaults to off, the shipped default, and off does no voice processing at all: nothing is embedded,
    recorded or stored. ``device`` keys the ledger entry (the shim claims for the same device)."""

    embed: Callable[[np.ndarray], np.ndarray]
    store: ProfileStore
    policy: Policy
    ledger: IdentityLedger
    clock: Callable[[], float] = time.monotonic
    mode: IdentityMode = IdentityMode.OFF
    device: str = ""
    windows: _windows.WindowPolicy = field(default_factory=_windows.WindowPolicy)
    learn: LearnRecorder | None = None

    def identify(self, samples: np.ndarray, rate: int = MODEL_RATE) -> Decision:
        return self._identify(samples, rate)[0]

    def _identify(self, samples: np.ndarray, rate: int) -> tuple[Decision, np.ndarray | None]:
        if rate != MODEL_RATE:
            raise ValueError(f"resample to {MODEL_RATE} Hz first (got {rate})")
        if self.mode == IdentityMode.OFF:
            return Decision.fail_closed("identity_off"), None
        try:
            r = _windows.assess(samples, self.embed, self.store, self.policy, self.windows, rate)
        except Exception:  # noqa: BLE001 - a broken model or decision must not leak a guess; logged, then fail closed
            log.exception("speaker embedding failed; resolving to restricted")
            return Decision.fail_closed("embed_error"), None
        return r.decision, r.embedding

    def on_transcript(self, samples: np.ndarray, transcript: str, rate: int = MODEL_RATE) -> Decision:
        """Decide and record. Prefer ``process``, which also guarantees the order against the transcript's release."""
        return self.process(samples, transcript, lambda _t: None, rate)

    def process(self, samples: np.ndarray, transcript: str, release: Callable[[str], None],
                rate: int = MODEL_RATE) -> Decision:
        """Decide, RECORD, and only then hand the transcript downstream. If the transcript were released first, the
        shim could claim a turn whose entry did not exist yet and fall back to whatever came by next."""
        if self.mode == IdentityMode.OFF:
            release(transcript)  # no voice processing, no entry: the shim's device profile decides
            return Decision.fail_closed("identity_off")
        d, emb = self._identify(samples, rate)
        try:
            self.ledger.record(transcript, d, device=self.device)
        except Exception:  # noqa: BLE001 - no entry means the shim resolves restricted; logged, transcript still flows
            log.exception("identity ledger record failed; the turn will resolve to restricted")
        if self.learn is not None:
            try:
                self.learn.observe(self.mode, d.label, emb)
            except Exception:  # noqa: BLE001 - learning must never cost a turn; logged
                log.exception("learn hook failed")
        release(transcript)
        return d
