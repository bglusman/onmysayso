"""An ESPHome voice device as a ``Transport``.

The device works in runs. A wake word, its button, or the end of a reply that asked for one starts a run: its microphone streams
until we end it. Which wake word it was decides whose run it is. We tell it when the speaker has finished, then give it a URL to play. It reports when that has been heard, and
starts the next run by itself when the reply said to go on. Its microphone is closed while it plays; its own "stop" and wake
words, and its button, cut a reply.

With ``barge_in`` one run lasts for the whole conversation instead (``_live``). The firmware closes the microphone when it is told that
the speech, the reply or the run is over, so it is told only the last. A reply is played by its media player, which its voice assistant
does not know about: that it has ended is read from the player's state, and whoever stops the run must stop the player too."""

from __future__ import annotations

import asyncio
import enum
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

from onmysayso_voice.transport import (
    BargeIn, PlaybackPolicy, Speaker, SpeakerStream, StreamUrlAdapter, Transport, TransportCapabilities, VoiceActivity, WakeGate,
)
from onmysayso_voice.transport.segment import FRAME_BYTES
from esphome_satellite.audio_server import AudioServer, Clip
from esphome_satellite.device import Device, Ev
from onmysayso_client.hearing import Ear, MicLevelLog, Recorder, TurnSource

log = logging.getLogger("esphome_satellite.transport")
_RESET = bytes(2)  # handed over with the policy saying "do not listen", which makes the core drop a half-heard utterance
UTTERANCE_S = 17.0  # longer than the longest utterance the core takes
SPEECH_FRAMES = 4  # this much speech in a row counts as someone talking
FETCH_S = 5.0
STOP_S = 2.0
CUT_S = 1.0  # a reply that ends this much early was stopped by the person
AGAIN_MIN_S, AGAIN_RATE = 1.5, 24000  # a noise ended the run: listen on when this much is left of the time to speak
REFUSED_CLEAR_S = 0.3  # after the refusal has reached the device
SETTLE_S = 0.2
HEAR_OUT_S = 0.2  # how often it looks whether somebody has finished
ECHO_SETTLE_MS = 500  # an echo canceller needs the start of a reply to adapt: speech in it does not cut


class Phase(enum.Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


class EspTransport(Transport):
    def __init__(self, speakers: list[Speaker], device: Device, server: AudioServer, wake_gate: WakeGate, vad: VoiceActivity, *,
                 listen_s: float, conversation_max_s: float, wake_words: Mapping[str, str] | None = None, barge_in: bool = False,
                 on_change: Callable[[], None] = lambda: None) -> None:
        """``speakers``: everyone this device can stand for, first the one for its button. ``wake_words``: id -> identity."""
        self.speakers, self._routing = speakers, Ear(speakers, lambda i: self._frames[i].put_nowait(_RESET))
        self._by_word = {w: next(s for s in speakers if s.identity == a) for w, a in (wake_words or {}).items()}
        self.device, self.server, self._gate, self._vad = device, server, wake_gate, vad
        self._listen_s, self._longest_s, self._changed = listen_s, conversation_max_s, on_change
        self._barge_in = barge_in
        self.more_to_hear: Callable[[str], bool] = lambda _: False  # is this account talking, or waiting to be answered?
        self.on_cut: Callable[[], Awaitable[None]] | None = None  # the person stopped the reply on the device
        self.on_judged: Callable[[str], None] = lambda _: None
        self.on_abandon: Callable[[], None] = lambda: None
        self.on_mic_closed: Callable[[], None] = lambda: None
        self.on_listen_start: Callable[[str, str], None] = lambda _acct, _src: None
        self.on_listen_end: Callable[[], None] = lambda: None
        self._listening = False
        self.recorder: Recorder | None = None
        self.mic_level = MicLevelLog(logger=log)
        self.playback_mode: Callable[[], str] = lambda: "off"  # "careful" or "button" while something this device hears plays
        self.phase, self.problem = Phase.IDLE, "connecting"
        self._live = False  # this run's microphone stays open through the replies
        self._beside = False  # the reply in progress is played by the media player
        self._said = self._stopping = False
        self._reply_of = self._ear  # whom the reply in progress is for, or the last one
        self.announced: str | None = None  # the account of what is being said outside a turn
        self.holding = False  # what was said is being read, or waits for its rest
        self._grace = False  # it listens past its time only for a sentence that had begun; once
        self.resetting: set[str] = set()  # whose stream is at a reset marker right now
        self._frames: dict[str, asyncio.Queue[bytes | None]] = {s.identity: asyncio.Queue() for s in speakers}
        self._over = asyncio.Event()
        self._clip: Clip | None = None
        self._played = asyncio.Event()
        self._stopped = asyncio.Event()  # no stopped sound is still to report its end
        self._stopped.set()
        self._turns = 0
        self._cancelled = False  # the person ended this turn before its answer came
        self._going_on = False  # the next run is a follow-up, not a new conversation
        self._refusal: asyncio.TimerHandle | None = None
        self._asked = False  # this listening was asked for by the wake word or the button
        self._pressed = False  # it was asked for by the button
        self._began = float("-inf")
        self._deadline: asyncio.TimerHandle | None = None
        self._carry, self._speech, self._spoke = b"", 0, False
        self._runner: asyncio.Task[None] | None = None
        self.floor: asyncio.Lock | None = None  # held by whatever speaks
        self._heard_until, self._again = 0.0, False
        self.outcome: str | None = None  # how the last turn ended, as the voice loop names it
        self.plays_here: Callable[[], bool] = lambda: False  # the core plays something in this room
        # This run listens after a silent start, over the music itself; and: the next one will.
        self._after_silence = self._opening = False
        self._reopening: asyncio.Task[None] | None = None

    @property
    def speaker(self) -> Speaker:
        return self._routing.speaker

    @property
    def _ear(self) -> str:
        return self._routing.identity

    @property
    def turn_source(self) -> TurnSource:
        """What this utterance followed: its button, a wake word, or follow-up listening. A button press is deliberate, so it
        is reported as ``TurnSource.BUTTON``, which the voice loop leaves out (it only forwards ``"wake"`` and ``"followup"``),
        so the core never asks whether it was meant for it. That holds until something is said back: what is heard after a
        reply is a follow-up like any other."""
        if self._pressed:
            return TurnSource.BUTTON
        return TurnSource.WAKE if self._asked else TurnSource.FOLLOWUP

    def capabilities(self) -> TransportCapabilities:
        if not callable(getattr(self.device, "play_media_url", None)):
            return TransportCapabilities()

        def play(_sid: str, url: str, _kind: str, _title: str, _seek: float | None, vol: int | None) -> None:
            if vol is not None and callable(ctrl := getattr(self.device, "control_media", None)):
                ctrl("volume", vol)
            self.device.play_media_url(url)

        def control(_sid: str, action: str, vol: int | None) -> None:
            if callable(ctrl := getattr(self.device, "control_media", None)):
                ctrl(action, vol)

        def bind_state(cb: Callable[[str], None] | None) -> None:
            if hasattr(self.device, "on_media"):
                self.device.on_media = cb if cb is not None else (lambda _state: None)

        return TransportCapabilities(stream=StreamUrlAdapter(play=play, control=control, bind_state=bind_state))

    # -- Transport ---------------------------------------------------------------------------------------------------------
    def recording_mark(self) -> int:
        return self.recorder.mark if self.recorder is not None else 0

    def forget_recording(self, heard: bytes, reply_mark: int) -> None:
        if self.recorder is not None:
            self.recorder.forget(heard, reply_mark)

    async def join(self) -> None:
        self._runner = asyncio.create_task(self.device.run(self))

    async def leave(self) -> None:
        await self.device.wake_words_on(True)  # not left without them for whoever talks to it next
        self.hang_up()
        self._live = False
        if self.phase is not Phase.IDLE:
            self.device.event(Ev.VOICE_ASSISTANT_RUN_END)
        if self._runner is not None:
            self._runner.cancel()
            await asyncio.gather(self._runner, return_exceptions=True)
        self._set(Phase.IDLE)
        await self.server.close()
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        self._emit_listen_end()

    def hang_up(self) -> None:
        if not self._over.is_set():
            self._over.set()
            for q in self._frames.values():
                q.put_nowait(None)

    async def streams(self) -> AsyncIterator[SpeakerStream]:
        for s in self.speakers:
            yield SpeakerStream(s, self._stream(s.identity))
        await self._over.wait()

    async def _stream(self, identity: str) -> AsyncIterator[bytes]:
        while (f := await self._frames[identity].get()) is not None:
            (self.resetting.add if f is _RESET else self.resetting.discard)(identity)
            yield f

    async def play(self, pcm: bytes, sample_rate: int) -> None:
        await self._stopped.wait()  # a timer that waited for its turn: neither the stopped reply's clip nor its end is its own
        if self._cancelled:
            return
        if self._clip is None:
            await self._begin(sample_rate)
        assert self._clip is not None
        self._clip.add(pcm)  # ignored once the device has reported the end
        if self._beside and self.recorder is not None:
            self.recorder.reply(self._whose(), pcm)

    async def _begin(self, rate: int) -> None:
        if not self.device.up:
            raise ConnectionError("the voice device is not connected")
        was = self.phase
        self._clip = clip = Clip(rate, flac=self.device.wants_flac)
        self._played.clear()
        url = self.server.offer(clip)
        go_on = self._go_on()
        self._set(Phase.SPEAKING)
        self._beside, self._said = self._live, True
        self._reply_of = self.announced or self.speaker.identity
        if self._live:
            go_on = False  # that is decided at its end
            self._no_deadline()
            self.device.event(Ev.VOICE_ASSISTANT_TTS_START, text="…")  # its light, and its own "stop" word
            self.device.play(url)
            if self.recorder is not None:
                self.recorder.reply_started(self._whose(), announcement=self.announced is not None)
        elif was is Phase.THINKING:
            self.device.event(Ev.VOICE_ASSISTANT_INTENT_END, continue_conversation="1" if go_on else "0")
            self.device.event(Ev.VOICE_ASSISTANT_TTS_START, text="…")  # it needs a text; what is said is not sent
            self.device.event(Ev.VOICE_ASSISTANT_TTS_END, url=url)
            self.device.event(Ev.VOICE_ASSISTANT_RUN_END)
        else:  # it asked for nothing: a timer is due, or an answer has a second part
            if was is Phase.LISTENING:
                self._forget()
                self.device.event(Ev.VOICE_ASSISTANT_STT_VAD_END)  # closes its microphone
                await asyncio.sleep(SETTLE_S)
            if not self._turns and not self._going_on:
                self._began = time.monotonic()
            self.device.announce(url, then_listen=go_on)
        if self._listening:
            self.on_listen_start(self._ear, "speaking")
        self._going_on = go_on

    def _go_on(self, *, after: bool = False) -> bool:
        """Listen again after this reply? Not after a goodbye, and not for ever: a television must not keep a conversation going."""
        if self.device.muted or self.playback_mode() != "off":
            return False  # muted, or while one plays: every request is asked for by the wake word or the button
        if self._after_silence and not self._opening:
            return False  # an answer to what may have been a singer or a narrator does not open it again
        if not self._turns and not after:
            return True  # the assistant spoke first: "stop" or "snooze" may follow
        return ((self._gate.mode == "always" or self._gate.window_open(self.speaker.identity))
                and time.monotonic() - self._began < self._longest_s)

    async def begun(self) -> bool:
        """Whether the device came for what is being said: until then it plays nothing."""
        if (clip := self._clip) is None:
            return False
        try:
            await asyncio.wait_for(clip.fetched.wait(), FETCH_S)
        except TimeoutError:
            return False
        return True

    async def drain(self) -> None:
        clip = self._clip
        if clip is None:
            return
        clip.close()
        try:
            if clip.fetched_at is None:
                try:
                    await asyncio.wait_for(self._played.wait(), FETCH_S)
                except TimeoutError:
                    pass
            if clip.fetched_at is None:
                raise ConnectionError(f"the device did not fetch the reply from {self.server.where}: is a firewall in the way?")
            try:
                await asyncio.wait_for(self._played.wait(), max(0.0, clip.seconds_left()) + FETCH_S)
            except TimeoutError:
                log.warning("the device did not report the end of a reply")
            if not self.device.up:
                raise ConnectionError("the device went away during a reply")
        finally:
            if self._clip is clip:
                self._over_with()

    async def stop(self) -> None:
        clip = self._clip
        if clip is None:
            return
        clip.close()
        if not self._played.is_set():
            self._going_on, self._stopping = False, self._beside
            self._stopped.clear()
            self.server.cut()
            self.device.stop_playing()
            try:  # its report of this end must not be taken for the end of the next reply
                await asyncio.wait_for(self._played.wait(), STOP_S)
            except TimeoutError:
                log.warning("the device did not confirm a stop")
            finally:
                self._stopping = False
                self._stopped.set()
        if self._clip is clip:
            self._over_with()

    def _over_with(self) -> None:
        """The reply in progress has ended."""
        self._clip = None
        if self._beside and self.recorder is not None:
            self.recorder.reply_ended(self._whose())
        self._beside = False
        if self.phase is not Phase.SPEAKING:
            return
        if not self._live:
            self._set(Phase.IDLE)
            if not self._going_on and not self._turns:
                self._emit_listen_end()
            elif self._listening:
                self.on_listen_start(self._ear, "followup")
            return
        if self._turns:
            self._set(Phase.THINKING)
        elif self.device.muted or self.playback_mode() != "off":
            self._end_run()
        elif self.announced is None and not self._go_on(after=True):  # cut before all of it was made, and its turn is over already
            if self._talking() and not self._grace:
                self._hear_out()
            else:
                self._end_run()
        else:
            self._listen(self._listen_s)

    def _whose(self) -> tuple[str, str]:
        """Whose microphone it is and whom the reply is for: a recording of one person holds neither for anybody else."""
        return self._ear, self._reply_of

    def _talking(self) -> bool:
        return self.holding or self.more_to_hear(self._ear)

    def _hear_out(self) -> None:
        """Its time is over in the middle of a sentence: that one is heard to its end, and no other (a television never stops)."""
        self._grace, self._heard_until = True, time.monotonic()
        self._deaf()
        self._spoke = True  # its end is not put off by more speech
        self._set(Phase.LISTENING)
        self._until(HEAR_OUT_S)
        self._emit_listen_start(self._ear, "speech")
        self.device.event(Ev.VOICE_ASSISTANT_STT_START)

    def _emit_listen_start(self, acct: str, src: str) -> None:
        self._listening = True
        self.on_listen_start(acct, src)

    def _emit_listen_end(self) -> None:
        self._listening = self._after_silence = False  # over with all parts of an answer: a timer that rings later is listened to again
        self.on_listen_end()

    def _listen(self, seconds: float) -> None:
        """The run goes on: wait this long for somebody to speak. Whoever is speaking already is not interrupted."""
        self._asked = self._asked and not self._said  # after a noise it still waits for what it was woken for
        self._routing.follow(idle=not self.more_to_hear(self._ear))
        self._gate.open_window(self._ear, seconds + UTTERANCE_S)
        self._deaf()
        self._heard_until = time.monotonic() + seconds
        self._set(Phase.LISTENING)
        self._until(seconds)
        self.device.event(Ev.VOICE_ASSISTANT_STT_START)
        self._emit_listen_start(self._ear, "followup")

    async def follow_playback(self) -> None:
        """Button only while something plays: the wake words are switched off on the device itself, and back on after."""
        await self.device.wake_words_on(self.playback_mode() != "button")

    def playback_began(self) -> None:
        """Something started playing: whatever is listening without having been asked to stops now."""
        if self.playback_mode() != "off" and self.phase is Phase.LISTENING and not self._asked:
            log.info("playback mode: closing the microphone that nobody asked to open")
            self._end_run()

    def awaiting_command(self) -> bool:
        """The microphone is open after the wake word or the button and nothing has answered yet, or somebody is speaking into it.
        Not a follow-up window in which nobody speaks: nothing was asked there."""
        return self.phase is Phase.LISTENING and (self._spoke or (self._asked and not self._said))

    # -- what the voice loop tells us ----------------------------------------------------------------------------------------
    def turn_started(self) -> None:
        self._turns += 1
        self._cancelled, self.outcome = False, None
        if self._said:  # something was said back already: this is what follows it, not what the button was pressed for
            self._pressed = False
        self._said = False
        if self.phase is Phase.LISTENING:
            if self._live:
                self._no_deadline()  # its light goes on showing that it listens, which it does
            else:
                self._forget()
                self.device.event(Ev.VOICE_ASSISTANT_STT_VAD_END)
            self.device.event(Ev.VOICE_ASSISTANT_INTENT_START)
            self._set(Phase.THINKING)

    def talking_with(self, account: str) -> None:
        """The voice says whose turn this is: what follows without a wake word is theirs too."""
        if self._turns != 1 or self.phase is Phase.LISTENING:
            return  # a late answer about an earlier request, while somebody already speaks or waits for the next one
        self._routing.point_to(account)

    def announcing_for(self, account: str) -> None:
        """The assistant is about to speak first, to this account: what is said back is theirs."""
        self.announced = account.lower()
        if not self._turns and self.phase is Phase.IDLE:
            self._routing.point_to(account)

    def turn_ended(self) -> None:
        self._turns = max(0, self._turns - 1)
        if not self._turns:
            self._cancelled = False
            if self.phase is Phase.IDLE and self._listening and not self._going_on:
                self._emit_listen_end()  # all parts of the answer were said
            if self.phase is not Phase.THINKING:
                return
            noise, left = self.outcome in (None, "empty", "echo"), self._heard_until - time.monotonic()
            # What was asked for is heard instead of an answer (music began): "louder" or "the other one" may follow as after one.
            self._opening = not self._said and self.outcome == "no_reply" and self.plays_here()
            answered = self._said or self._opening
            if self._live:
                if self.device.muted or self.outcome == "window_closed":
                    self._end_run()
                elif not (self._go_on(after=True) if answered else noise and left > 0 and self.playback_mode() == "off"):
                    if self._talking() and not self._grace and self.playback_mode() == "off":
                        self._hear_out()
                    else:
                        self._end_run()
                else:
                    self._grace = self._grace and not self._said
                    self._after_silence, self._opening = self._opening or (self._after_silence and not answered), False
                    self._listen(self._listen_s if answered else left)
            elif answered and self.floor is not None and self._go_on(after=True):
                self._reopening = asyncio.create_task(self._listen_on(self.floor, again=False))
            else:  # nothing was said: not for us, or not understood
                if self.floor is not None and noise and left > AGAIN_MIN_S and self.playback_mode() == "off":
                    self._reopening = asyncio.create_task(self._listen_on(self.floor))
                else:
                    self._end_run()

    async def _listen_on(self, floor: asyncio.Lock, *, again: bool = True) -> None:
        """The device opens its microphone again only after a reply, so it gets a silent one. ``again``: a noise ended this run early,
        and it still waits for what it was woken for."""
        async with floor:
            if self.phase is not Phase.THINKING or self._turns:
                return
            self._again = again
            self._opening = self._opening or self._after_silence  # a noise in that moment does not end it
            try:
                await self.play(bytes(int(AGAIN_RATE * 0.1) * 2), AGAIN_RATE)
                await self.drain()
            except ConnectionError as e:
                log.warning("the microphone could not be opened again: %s", e)
                self._again = False
                if self.phase is not Phase.IDLE:
                    self._end_run()

    # -- what the device tells us (``device.Handler``) -------------------------------------------------------------------------
    def _clear_refusal(self) -> None:
        """The device takes a refusal for an error and shows it until told that the run is over."""
        self._refusal = asyncio.get_running_loop().call_later(REFUSED_CLEAR_S, self.device.event, Ev.VOICE_ASSISTANT_RUN_END)

    async def on_start(self, wake_word: str | None) -> bool | None:
        if self._refusal is not None:
            self._refusal.cancel()  # a run that begins now must not be ended by the last one's refusal
            self._refusal = None
        if wake_word is not None and self.playback_mode() == "button":
            log.info("playback mode: only the button starts a request, the wake word is ignored")
            self._clear_refusal()
            return False
        if wake_word is None and self._going_on and self.playback_mode() != "off":
            log.info("playback mode: the follow-up listen granted before something played is refused")
            self._going_on = False
            self._clear_refusal()
            self._emit_listen_end()
            return False
        listen_src = "wake" if wake_word is not None else ("followup" if self._going_on else "button")
        if wake_word is not None or not self._going_on:
            self._began = time.monotonic()
            self._routing.speaker = self._by_word.get(wake_word or "", self.speakers[0])
        again, self._again = self._again and self._going_on and wake_word is None, False
        if not again:
            self._heard_until = time.monotonic() + self._listen_s
        if not again:  # a microphone opened again after a noise is still waiting for what it was woken or pressed for
            self._asked = wake_word is not None or not self._going_on
            self._pressed = self._asked and wake_word is None
        self._after_silence, self._opening = self._opening and self._going_on, False
        self._going_on, self._routing.identity = False, self.speaker.identity
        self._emit_listen_start(self.speaker.identity, listen_src)
        # While something plays, the microphone is never left open over a reply: it would take the TV for the next request.
        self._live = self._barge_in and self.device.can_listen_while_playing and self.playback_mode() == "off"
        self._said = False
        self._grace = False
        self._forget()
        self._gate.open_window(self.speaker.identity, self._listen_s + UTTERANCE_S)  # it woke by its own means: no phrase needed
        if self.recorder is not None:
            self.recorder.run_started(self.speaker.identity)
        self._set(Phase.LISTENING)
        self._deadline = asyncio.get_running_loop().call_later(max(0.0, self._heard_until - time.monotonic()), self._nobody_spoke)
        self.device.event(Ev.VOICE_ASSISTANT_RUN_START)
        self.device.event(Ev.VOICE_ASSISTANT_STT_START)

    async def on_audio(self, pcm: bytes) -> None:
        self.mic_level.feed(pcm)
        # Asked each time: something may have started playing since the run did.
        if not (self.phase is Phase.LISTENING or (self._live and self.playback_mode() == "off")) or self._over.is_set():
            return
        if self.recorder is not None:
            if not self._beside or self.recorder.keeps(*self._whose()):  # what is said for somebody else can be heard in it
                self.recorder.write(self._ear, pcm)
        if self.phase is Phase.LISTENING:
            self._notice_speech(pcm)
        self._frames[self._ear].put_nowait(pcm)

    async def on_stop(self, abort: bool) -> None:
        """The person ended it with the button or a wake word (or, not ``abort``, the device ended its audio)."""
        if self.phase is Phase.LISTENING:
            if abort:
                self.on_abandon()
            self._forget()
            self._end_run()
        elif self.phase is Phase.THINKING and abort:
            self._cancelled = True
            self.on_abandon()  # they may have said more meanwhile
            self._end_run()
        elif self.phase is Phase.SPEAKING and self._live:  # the microphone is closed now, but its player plays on
            log.info("the reply was stopped on the device: its button, a wake word or its own \"stop\"")
            self.on_judged("stopped on the device")
            if self.recorder is not None:
                self.recorder.note(self._whose(), "stopped_on_device")
            self._live = False
            self.on_abandon()
            self._forget()
            self.device.event(Ev.VOICE_ASSISTANT_RUN_END)  # now: once the player is quiet, the next run may have begun
            if self.on_cut is not None:
                await self.on_cut()

    async def on_player_quiet(self) -> None:
        if self._stopping or (self._beside and self._clip is not None and self._clip.fetched_at is not None):  # else it was another sound, such as its wake tone
            await self.on_played()

    def heard_over(self, why: str) -> None:
        """What became of something heard while the reply played."""
        self.on_judged(why)
        if self.recorder is not None:  # also when the reply has ended meanwhile
            self.recorder.note(self._whose(), "over_reply", why=why)

    async def on_played(self) -> None:
        if self._stopping:  # what ``stop`` waits for; whoever waited for the reply may have let go of it already
            self._played.set()
            return
        clip = self._clip
        if clip is None or self._played.is_set():
            return
        early = clip.fetched_at is not None and (not clip.closed or clip.seconds_left() > CUT_S)
        self._played.set()
        if early:
            clip.close()
            self.server.cut()
            self._going_on = False
            if self.on_cut is not None:
                await self.on_cut()

    def on_state(self, problem: str | None) -> None:
        self.problem = problem
        if problem is not None:
            self.on_mic_closed()
            self._emit_listen_end()
            self._going_on = self._live = False
            self._forget()
            self.server.cut()
            self._played.set()  # nothing more will be heard: whoever waits must not wait on
            self._set(Phase.IDLE)
        elif self._barge_in and not self.device.can_listen_while_playing:
            log.error("[listening] barge_in is not used: this device cannot listen while it plays. Its button stops a reply")
        self._changed()

    def on_mute(self) -> None:
        if self.device.muted:
            self.on_mic_closed()
            self._going_on = False
            if self.phase is Phase.LISTENING:
                self._forget()
                self._end_run()
            elif self._live:
                self._forget()  # half a sentence; the reply is heard out, and the run ends with it
        self._changed()

    # -- helpers -------------------------------------------------------------------------------------------------------------
    def _notice_speech(self, pcm: bytes) -> None:
        """Only for the device's lights and the "nobody spoke" limit. Where an utterance ends is the core's decision."""
        if self._spoke:
            return
        data = self._carry + pcm
        n = len(data) // FRAME_BYTES * FRAME_BYTES
        self._carry = data[n:]
        for i in range(0, n, FRAME_BYTES):
            self._speech = self._speech + 1 if self._vad.is_speech(data[i:i + FRAME_BYTES]) else 0
            if self._speech >= SPEECH_FRAMES:
                self._spoke = True
                self._emit_listen_start(self._ear, "speech")
                self.device.event(Ev.VOICE_ASSISTANT_STT_VAD_START)
                self._until(UTTERANCE_S)
                return

    def _no_deadline(self) -> None:
        if self._deadline is not None:
            self._deadline.cancel()
            self._deadline = None

    def _until(self, seconds: float) -> None:
        self._no_deadline()
        self._deadline = asyncio.get_running_loop().call_later(seconds, self._nobody_spoke)

    def _nobody_spoke(self) -> None:
        self._deadline = None
        if self._live and self._talking() and time.monotonic() < self._heard_until + UTTERANCE_S:
            self._until(HEAR_OUT_S)  # they began over the reply, or what they said is still being looked at
            return
        if self.phase is Phase.LISTENING:
            self._forget()
            self._end_run()

    def _end_run(self) -> None:
        self._opening = False
        if self._live:
            self._live = False
            self._forget()
        self._going_on = False
        self.device.event(Ev.VOICE_ASSISTANT_RUN_END)
        self._set(Phase.IDLE)
        self._emit_listen_end()

    def _forget(self) -> None:
        """This stretch of audio is over: it must not run into the next one."""
        self._no_deadline()
        self._deaf()
        if not self._over.is_set():
            self._frames[self._ear].put_nowait(_RESET)

    def _deaf(self) -> None:
        self._carry, self._speech, self._spoke = b"", 0, False
        if (reset := getattr(self._vad, "reset", None)) is not None:
            reset()  # it was not fed to the end of the speech, and would take the silence of the next run for speech

    def _set(self, phase: Phase) -> None:
        if phase is not self.phase:
            self.phase = phase
            log.info("phase %s", phase.value)
            self._changed()


class ResetPolicy:
    """The microphone is closed while the device plays, unless ``barge_in`` says what cuts a reply: so there is nothing to mute here,
    only the reset marker is not heard."""

    def __init__(self, barge_in: BargeIn | None = None) -> None:
        self.transport: EspTransport | None = None
        self._barge_in = barge_in
        self.ignore_ms = barge_in.ignore_ms if barge_in is not None else 0

    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        return not (self.transport is not None and speaker.identity in self.transport.resetting)

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool, speech_ms: int = 0, played_ms: int = 0) -> bool:
        return self._barge_in is not None and self._barge_in.barge_in(speaker, playing=playing, speaking=speaking, speech_ms=speech_ms, played_ms=played_ms)


_: type[PlaybackPolicy] = ResetPolicy
