"""Phone conversations use local speech models and never play audio on the laptop."""
from __future__ import annotations

import asyncio
import io
import re
import wave
from pathlib import PureWindowsPath
from typing import Awaitable, Callable

import numpy as np


def phone_speech_text(text: str) -> str:
    """Keep exact paths in chat, but speak short file names instead of drive addresses."""
    spoken = re.sub(r'```[\s\S]*?```', "I've included the code in our conversation.", text)

    def file_name(match):
        path = PureWindowsPath(match[0].strip())
        extension = path.suffix.lower()
        kinds = {'.py': 'Python file', '.html': 'HTML file', '.js': 'JavaScript file',
                 '.ts': 'TypeScript file', '.json': 'JSON file', '.md': 'document'}
        name = path.stem if extension in kinds else path.name
        name = name.replace('_', ' ').replace('-', ' ')
        kind = ' '+kinds[extension] if extension in kinds else ''
        return name+kind

    spoken = re.sub(r'\b[A-Za-z]:[\\/][^\r\n]*?(?=[.,;!?](?:\s|$)|\r?\n|$)', file_name, spoken)
    spoken = re.sub(r'[*_#`]+', '', spoken)
    return spoken


class PhoneConversation:
    def __init__(self, answer: Callable[[str, str], Awaitable[str]], recognizer, tts) -> None:
        self._answer = answer
        self._recognizer = recognizer
        self._tts = tts
        self._lock = asyncio.Lock()
        self._prepared_greetings: dict[str, bytes] = {}

    async def prepare_greeting(self, announcement: str) -> None:
        """Prepare callback speech before ringing, so Answer does not wait for synthesis."""
        async with self._lock:
            if announcement not in self._prepared_greetings:
                self._prepared_greetings[announcement] = await self._wav(announcement)
            while len(self._prepared_greetings) > 2:
                self._prepared_greetings.pop(next(iter(self._prepared_greetings)))

    async def message(self, text: str, session: str) -> dict:
        text = text.strip()
        if not text or len(text) > 4000:
            raise ValueError("Send a message between 1 and 4,000 characters.")
        async with self._lock:
            reply = await self._answer(text, f"phone:{session}")
        return {"text": text, "reply": reply or "Please try asking that another way."}

    async def greeting(self, session: str, announcement: str = "") -> dict:
        async with self._lock:
            reply = announcement or "Hi, it's Spidy. I'm here. What can I help you with?"
            audio = self._prepared_greetings.pop(reply, None)
            return {"text": "", "reply": reply, "audio": audio if audio is not None else await self._wav(reply)}

    async def voice(self, pcm: bytes, session: str) -> dict:
        if len(pcm) < 6400 or len(pcm) > 960000 or len(pcm) % 2:
            raise ValueError("Speak for a moment, then pause so I can answer.")
        async with self._lock:
            if self._recognizer is None:
                raise RuntimeError("Speech recognition is unavailable. Send a message instead.")
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            transcript = await self._recognizer.transcribe(audio)
            text = (getattr(transcript, "text", "") or "").strip()
            if not text or getattr(transcript, "is_empty", False):
                raise ValueError("I didn't catch that. Please try again.")
            reply = await self._answer(text, f"phone:{session}")
            reply = reply or "Please try asking that another way."
            return {"text": text, "reply": reply, "audio": await self._wav(reply)}

    async def _wav(self, text: str) -> bytes:
        # Piper is explicitly selected for the phone: no paid TTS provider.
        spoken = phone_speech_text(text)
        buffer = await self._tts.synthesize(spoken)
        samples = np.asarray(buffer.samples, dtype=np.float32).reshape(-1)
        rate = int(buffer.sample_rate)
        if not samples.size or not 8000 <= rate <= 48000:
            raise RuntimeError("The local Spidy voice isn't ready. Please try the call again.")
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        return output.getvalue()
