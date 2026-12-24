"""The satellite against the REAL core in a subprocess, with a fake device, model and Home Assistant."""

import asyncio
import json

from core_fixture import CoreProcess, sha256_hex
from espfakes import ACCOUNT, FakeDevice, Stt, Tts, config, noise, until

from esphome_satellite.session import Session
from librarian_voice.transport import EnergyVad

TOKEN = "CANARY_ESPHOME_TOKEN_1234"


async def test_a_spoken_request_reaches_the_core_and_the_answer_is_played(tmp_path):
    core = CoreProcess(tmp_path)
    raw = json.loads(core.cfg_path.read_text())
    raw["devices"].append({"device_id": "kitchen-voice", "token_sha256": sha256_hex(TOKEN), "user": None, "ceiling": "unknown",
                           "gateway": True, "attested_accounts": {ACCOUNT: {"person": "Alice", "ceiling": "adult"}}})
    core.cfg_path.write_text(json.dumps(raw))
    core.start()
    dev, tts = FakeDevice(), Tts()
    s = Session(config(core={"url": core.ws_url}), environ={"ESP_TOKEN": TOKEN}, stt=Stt("turn on the office light"), tts=tts,
                vad_factory=EnergyVad, make_client=dev.client, retry_s=0.05)
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.core_problem is None and s.transport.problem is None, 15)
        await dev.wake()
        await dev.say(noise(0.6))
        await until(lambda: bool(dev.heard), 15)
        assert [r["path"] for r in core.ha.requests] == ["/api/services/light/turn_on"]
        assert "Done" in tts.said[0]
    finally:
        s.quit()
        await asyncio.wait_for(task, 10)
        core.stop()
