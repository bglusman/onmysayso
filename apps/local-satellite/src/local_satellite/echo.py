"""Keeping our own voice out of the microphone. Three modes, set per site (``[echo] mode``):

``mute``      the microphone is not listened to while a reply plays. In a short tail after it, only talk that goes on past the tail counts. Always safe, no barge-in.
``device``    the hardware cancels its own sound (a USB speakerphone, or a microphone array playing through its own jack).
``software``  WebRTC's echo canceller (livekit's audio processing module), given exactly what the speaker played.
"""

from __future__ import annotations

from typing import Any

from onmysayso_voice.transport.types import SAMPLE_RATE

ECHO_MODES = ("mute", "device", "software")
_TEN_MS = SAMPLE_RATE // 100 * 2  # the module takes exactly 10 ms at a time


class SoftwareEcho:
    def __init__(self) -> None:
        from livekit import rtc
        self._rtc = rtc
        self._apm: Any = rtc.AudioProcessingModule(echo_cancellation=True, high_pass_filter=True)
        self._near = self._far = b""

    def played(self, pcm: bytes) -> None:
        """What the speaker played, silence included, in the order it was played."""
        self._far += pcm
        while len(self._far) >= _TEN_MS:
            chunk, self._far = self._far[:_TEN_MS], self._far[_TEN_MS:]
            self._apm.process_reverse_stream(self._rtc.AudioFrame(chunk, SAMPLE_RATE, 1, _TEN_MS // 2))

    def clean(self, pcm: bytes) -> bytes:
        self._near += pcm
        out = []
        while len(self._near) >= _TEN_MS:
            chunk, self._near = self._near[:_TEN_MS], self._near[_TEN_MS:]
            frame = self._rtc.AudioFrame(chunk, SAMPLE_RATE, 1, _TEN_MS // 2)
            self._apm.process_stream(frame)
            out.append(bytes(frame.data))
        return b"".join(out)
