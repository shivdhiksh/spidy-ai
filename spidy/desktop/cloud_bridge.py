"""Outbound-only laptop connection to the owner's optional Spidy Cloud worker."""

from __future__ import annotations

import asyncio
import json
import os
import re
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path

from spidy.desktop.phone_call import load_pairing_key
from spidy.logging.logger import get_logger

log = get_logger(__name__)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, url):
        return None


def _tls_context():
    if sys.platform == "win32":
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    return ssl.create_default_context()


def cloud_url(value: str) -> str:
    value = value.rstrip("/")
    if not re.fullmatch(r"https://[a-zA-Z0-9-]+\.[a-zA-Z0-9-]+\.workers\.dev", value):
        raise ValueError("Use your own HTTPS workers.dev Spidy address.")
    return value


class CloudLaptopBridge:
    def __init__(self, url, answer):
        self.url = cloud_url(url)
        self.answer = answer
        self._task = None
        self._jobs = set()

    @classmethod
    def configured(cls, answer):
        path = Path(os.environ.get("APPDATA", str(Path.home()))) / "Spidy" / "cloud_connection.json"
        if not path.exists():
            return None
        try:
            return cls(json.loads(path.read_text(encoding="utf-8"))["url"], answer)
        except (ValueError, KeyError, OSError) as exc:
            log.warning("Spidy Cloud configuration needs attention: {e}", e=exc)
            return None

    def _post(self, path, payload):
        key = load_pairing_key()
        if not key:
            raise RuntimeError("Pair the phone before connecting Spidy Cloud.")
        request = urllib.request.Request(
            self.url + path,
            json.dumps(payload).encode(),
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
                "User-Agent": "Spidy-Companion/0.6",
            },
        )
        opener = urllib.request.build_opener(
            _NoRedirect(), urllib.request.HTTPSHandler(context=_tls_context())
        )
        with opener.open(request, timeout=30) as response:
            return json.load(response)

    async def post(self, path, payload):
        return await asyncio.to_thread(self._post, path, payload)

    def start(self):
        self._task = asyncio.create_task(self._loop(), name="spidy-cloud-laptop")

    async def stop(self):
        pending = ([self._task] if self._task is not None else []) + list(self._jobs)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    async def _loop(self):
        while True:
            try:
                result = await self.post("/v1/laptop/poll", {})
                for job in result.get("jobs", []):
                    task = asyncio.create_task(self._execute(job))
                    self._jobs.add(task)
                    task.add_done_callback(self._jobs.discard)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("Spidy Cloud is unreachable; retrying: {e}", e=exc)
            await asyncio.sleep(5)

    async def _execute(self, job):
        try:
            try:
                result = await self.answer(str(job["request"]), "phone:cloud")
            except Exception as exc:
                result = "The laptop task failed: " + str(exc)
            await self.post("/v1/laptop/result", {"id": job["id"], "result": str(result)[:4000]})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("Could not report cloud task result: {e}", e=exc)

    async def notify(self, announcement):
        result = await self.post("/v1/laptop/notify", {"announcement": announcement})
        for _ in range(30):
            state = await self.post("/v1/laptop/call-status", {"call_id": result["call_id"]})
            if state.get("state") in ("ringing", "answered") and state.get("delivered"):
                return
            if state.get("state") in ("declined", "missed", "ended"):
                raise RuntimeError("The cloud call was not answered.")
            await asyncio.sleep(1)
        raise RuntimeError("The cloud call is queued, but the phone has not connected yet.")
