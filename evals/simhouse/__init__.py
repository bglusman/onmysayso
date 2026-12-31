"""Simulated household evaluation harness (``evals/simhouse``).

Runs whole multi-turn conversations through the real satellite transports, voice loop,
wake gate, turn detection, voice recognition, introductions, recording, and household
core in one process against an in-memory fake house (lights, media players, books,
weather, timers, alarms, reminders, announcements, memory).
"""

from __future__ import annotations

SATELLITES: tuple[str, ...] = ("room_speaker", "computer", "matrix_call", "matrix_chat")

__all__ = ["SATELLITES"]
