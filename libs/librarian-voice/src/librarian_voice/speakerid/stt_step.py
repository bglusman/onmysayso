"""The speaker-ID step that runs beside STT: embed the utterance, decide, record to the ledger."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from librarian_voice.speakerid.ledger import IdentityLedger
from librarian_voice.speakerid.policy import Decision, Policy, ProfileStore, decide

log = logging.getLogger(__name__)
MODEL_RATE = 16000


@dataclass
class SpeakerIdStep:
    """``embed``: float32 16 kHz mono samples -> vector. Any embedder failure resolves to RESTRICTED, never to a
    guess, and is logged (never swallowed)."""

    embed: Callable[[np.ndarray], np.ndarray]
    store: ProfileStore
    policy: Policy
    ledger: IdentityLedger
    clock: Callable[[], float] = time.monotonic

    def identify(self, samples: np.ndarray, rate: int = MODEL_RATE) -> Decision:
        if rate != MODEL_RATE:
            raise ValueError(f"resample to {MODEL_RATE} Hz first (got {rate})")
        seconds = len(samples) / rate
        try:
            scores = self.store.scores(self.embed(samples)) if seconds > 0 else {}
        except Exception:  # noqa: BLE001 - a broken model must not leak a guess; logged, then fail closed
            log.exception("speaker embedding failed; resolving to restricted")
            return Decision.fail_closed("embed_error")
        try:
            return decide(scores, self.store.roles, seconds, self.policy)
        except Exception:  # noqa: BLE001 - same rule: log, then fail closed
            log.exception("identity decision failed; resolving to restricted")
            return Decision.fail_closed("decide_error")

    def on_transcript(self, samples: np.ndarray, transcript: str, rate: int = MODEL_RATE) -> Decision:
        """Call after STT finishes (or in parallel with it, then record once the text exists)."""
        d = self.identify(samples, rate)
        self.ledger.record(transcript, d)
        return d
