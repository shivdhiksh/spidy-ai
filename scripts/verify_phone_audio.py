"""Exercise real local Piper -> Whisper -> Brain -> Piper; no paid API or microphone.

Run with --serve to expose the diagnostic Brain over a temporary Tailscale phone
bridge for Android emulator checks. Its pairing key is kept in a temporary file.
This does not change the user's normal pairing.
"""
from __future__ import annotations
import argparse
import asyncio
import io
import json
import os
from pathlib import Path
import secrets
import wave

import numpy as np
from scipy.signal import resample_poly

from spidy.brain.brain import Brain
from spidy.config.manager import ConfigManager
from spidy.core.app import SpidyCore
from spidy.core.event_bus import EventBus
from spidy.skills.registry import SkillRegistry


async def main(serve: bool):
    cfg = ConfigManager().load()
    core = SpidyCore()
    core._settings = cfg
    core._brain = Brain(bus=EventBus(), config=cfg.reasoning, skill_registry=SkillRegistry(), llm_client=None, user_name="Phone diagnostic")
    await core._brain.start()
    pipeline = await core._phone_pipeline()
    out = Path("android/qa")
    out.mkdir(parents=True, exist_ok=True)
    question = await pipeline._tts.synthesize("Who created you?")
    audio = resample_poly(question.samples, 320, 441) if question.sample_rate == 22050 else resample_poly(question.samples, 16000, question.sample_rate)
    pcm = (np.clip(audio,-1,1)*32767).astype("<i2").tobytes()
    result = await core._process_phone_audio(pcm, "voice-diagnostic")
    (out/"spoken-reply.wav").write_bytes(result["audio"])
    with wave.open(io.BytesIO(result["audio"]), "rb") as wav:
        info = {"transcript": result["text"], "reply": result["reply"], "seconds": wav.getnframes()/wav.getframerate()}
    assert "creat" in result["text"].lower(), info
    assert info["seconds"] > .5, info
    (out/"audio-check.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info), flush=True)
    if serve:
        from spidy.desktop.phone_call import PhoneHub, get_tailscale_ipv4
        loop = asyncio.get_running_loop()
        def sync(coro): return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=180)
        hub = PhoneHub(get_tailscale_ipv4(), lambda pcm,sid: sync(core._process_phone_audio(pcm,sid)), lambda text,sid: sync(core._process_phone_message(text,sid)), lambda sid: sync(core._process_phone_greeting(sid)))
        key = secrets.token_hex(16)
        hub.set_pairing_key(key)
        hub.start()
        path = Path(os.environ["TEMP"])/"spidy-phone-diagnostic.json"
        path.write_text(json.dumps({"address":hub.phone_url,"key":key}), encoding="utf-8")
        print("Diagnostic phone bridge ready", flush=True)
        try:
            await asyncio.sleep(1200)
        finally:
            hub.stop();path.unlink(missing_ok=True)
    await core._brain.stop()


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--serve",action="store_true")
    asyncio.run(main(parser.parse_args().serve))
