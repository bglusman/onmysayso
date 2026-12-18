"""Learn mode hooks: per-person, consented, embeddings only.

In ``learn`` mode nothing is restricted by voice; decisions are logged and, only for a person who has consented, the
clip embedding may be handed to a sink for later (supervised) enrolment. RAW AUDIO IS NEVER PASSED OR STORED: a sink
takes a vector, and anything the size of audio is refused. The supervised enrolment flow itself is a separate task.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from librarian_voice.speakerid.access import IdentityMode

log = logging.getLogger("librarian_voice.identity")
MAX_EMBEDDING_DIM = 1024  # speaker embeddings are 192-512; a raw audio clip is thousands of samples


class ConsentRegistry(Protocol):
    def has_consent(self, person: str) -> bool: ...


class EmbeddingSink(Protocol):
    def store(self, person: str, embedding: np.ndarray) -> None: ...


@dataclass
class ConsentSet:
    """In-memory consent list (the real one is owner-managed config). Empty means nobody has consented."""

    people: set[str] = field(default_factory=set)

    def has_consent(self, person: str) -> bool:
        return person in self.people


@dataclass
class LearnRecorder:
    consent: ConsentRegistry
    sink: EmbeddingSink | None = None

    def observe(self, mode: IdentityMode, person: str | None, embedding: np.ndarray | None) -> bool:
        """True if an embedding was handed to the sink. Only in learn mode, only for a named person who consented."""
        if mode != IdentityMode.LEARN or self.sink is None or person is None or embedding is None:
            return False
        if not self.consent.has_consent(person):
            return False
        v = np.asarray(embedding, dtype=np.float32).ravel()
        if v.size == 0 or v.size > MAX_EMBEDDING_DIM or not np.all(np.isfinite(v)):
            log.warning("learn: refusing a value that is not a speaker embedding (size %d)", v.size)
            return False
        self.sink.store(person, v)
        return True
