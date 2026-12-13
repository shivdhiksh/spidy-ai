"""Private, token-authenticated phone ring bridge over the Tailscale network.

The HTTP server binds only to this computer's Tailscale IPv4 address, so it is
not exposed on the ordinary LAN or public internet. Useful endpoints require
the high-entropy pairing key shown by SPIDY Phone.
"""
from __future__ import annotations

import hmac
import base64
import ipaddress
import json
import os
import re
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

_KEY_RE = re.compile(r"^[0-9a-f]{32}$")
_MAX_BODY = 24000
_MAX_AUDIO_BODY = 1_000_000
_TAILSCALE_IPV4 = ipaddress.ip_network("100.64.0.0/10")


def _pairing_path() -> Path:
    return Path(os.environ.get("APPDATA", str(Path.home()))) / "Spidy" / "phone_pairing.bin"


def load_pairing_key() -> str:
    """The pairing secret is encrypted for the current Windows user with DPAPI."""
    try:
        import win32crypt
        key = win32crypt.CryptUnprotectData(_pairing_path().read_bytes(), None, None, None, 0)[1].decode("ascii")
        return key if _KEY_RE.fullmatch(key) else ""
    except Exception:
        return ""


def save_pairing_key(key: str) -> None:
    if not _KEY_RE.fullmatch(key):
        raise ValueError("Invalid phone pairing key")
    import win32crypt
    path = _pairing_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(win32crypt.CryptProtectData(key.encode("ascii"), "Spidy phone pairing", None, None, None, 0))


def get_tailscale_ipv4() -> str:
    """Return this device's connected Tailscale IPv4 address."""
    executable = shutil.which("tailscale") or shutil.which("tailscale.exe")
    if not executable:
        candidates = (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Tailscale" / "tailscale.exe",
        )
        executable = next((str(path) for path in candidates if path.is_file()), "")
    if not executable:
        raise FileNotFoundError("Tailscale is not installed on this computer.")

    try:
        result = subprocess.run(
            [executable, "ip", "-4"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=8, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("Could not read the Tailscale connection. Open Tailscale and try again.") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(detail or "Tailscale is not connected. Open Tailscale and sign in.")

    for value in result.stdout.split():
        try:
            address = ipaddress.ip_address(value)
        except ValueError:
            continue
        if address.version == 4 and address in _TAILSCALE_IPV4:
            return str(address)
    raise RuntimeError("Tailscale is not connected. Open Tailscale and sign in.")


class PhoneHub:
    """Tailscale-only HTTP signaling service for one paired foreground phone."""

    def __init__(self, tailscale_ip: str, voice_turn_handler=None, message_handler=None, greeting_handler=None) -> None:
        address = ipaddress.ip_address(tailscale_ip)
        if address.version != 4 or address not in _TAILSCALE_IPV4:
            raise ValueError("The phone bridge must bind to this computer's Tailscale IPv4 address.")
        self.tailscale_ip = str(address)
        self._condition = threading.Condition()
        self._state_lock = threading.Lock()
        self._pairing_key = ""
        self._last_seen = 0.0
        self._call: dict | None = None
        self._stopped = False
        self._voice_turn_handler = voice_turn_handler
        self._message_handler = message_handler
        self._greeting_handler = greeting_handler
        self._voice_turn_lock = threading.Lock()

        hub = self

        class Handler(BaseHTTPRequestHandler):
            server_version = ""
            sys_version = ""

            def setup(self):
                super().setup()
                self.connection.settimeout(35)

            def log_message(self, _format: str, *args: object) -> None:
                # Do not log request headers, bearer tokens, or phone data.
                return

            def _reply(self, status: int, data: dict[str, object]) -> None:
                body = json.dumps(data, separators=(",", ":")).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def _reply_audio(self, body: bytes) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self) -> bool:
                supplied = self.headers.get("Authorization", "")
                expected = f"Bearer {hub._pairing_key}" if hub._pairing_key else ""
                return bool(expected) and hmac.compare_digest(supplied, expected)

            def _read_json(self) -> dict[str, object] | None:
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if size < 0 or size > _MAX_BODY:
                        return None
                    raw = self.rfile.read(size)
                    value = json.loads(raw.decode("utf-8")) if raw else {}
                    return value if isinstance(value, dict) else None
                except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
                    return None

            def do_GET(self) -> None:  # noqa: N802 - stdlib handler contract
                self._reply(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802 - stdlib handler contract
                if self.path not in ("/v1/poll", "/v1/decision", "/v1/voice", "/v1/turn", "/v1/message", "/v1/call", "/v1/hello"):
                    self._reply(404, {"error": "not found"})
                    return
                if not self._authorized():
                    # Avoid revealing the existence of API endpoints to scanners.
                    self._reply(404 if hub._pairing_key else 503,
                                {"error": "not found" if hub._pairing_key else "not paired"})
                    return
                with hub._condition:
                    hub._last_seen = time.monotonic()
                    hub._condition.notify_all()

                if self.path == "/v1/poll":
                    self._reply(200, hub._poll())
                    return

                if self.path in ("/v1/message", "/v1/call", "/v1/hello"):
                    payload = self._read_json()
                    if payload is None:
                        self._reply(400, {"error": "invalid request"})
                        return
                    session = payload.get("conversation_id", "default")
                    if not isinstance(session, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", session):
                        self._reply(400, {"error": "invalid conversation"})
                        return
                    if self.path == "/v1/call":
                        with hub._condition:
                            if hub._call and hub._call["state"] in ("ringing", "answered"):
                                self._reply(409, {"error": "A call is already in progress."})
                                return
                            hub._call = {"call_id": os.urandom(16).hex(), "state": "answered", "delivered": True, "session": session, "started": time.monotonic()}
                            hub._condition.notify_all()
                            self._reply(200, {"call_id": hub._call["call_id"], "status": "in_call"})
                        return
                    if self.path == "/v1/hello":
                        with hub._condition:
                            active = hub._call
                            if not active or active["call_id"] != payload.get("call_id") or active["state"] != "answered":
                                self._reply(409, {"error": "The call has ended."})
                                return
                            session = str(active.get("session", active["call_id"]))
                        handler = hub._greeting_handler
                        args = (session, str(active['announcement'])) if active.get('announcement') else (session,)
                    else:
                        text = payload.get("text", "")
                        if not isinstance(text, str) or not text.strip() or len(text) > 4000:
                            self._reply(400, {"error": "Enter a message of up to 4,000 characters."})
                            return
                        handler = hub._message_handler
                        args = (text, session)
                    if handler is None:
                        self._reply(503, {"error": "Update and restart Spidy on your laptop."})
                        return
                    try:
                        with hub._voice_turn_lock:
                            result = dict(handler(*args))
                        if self.path == '/v1/hello':
                            from spidy.logging.logger import get_logger
                            get_logger(__name__).info('Phone greeting delivered | callback={callback}', callback=bool(active.get('announcement')))
                        if "audio" in result:
                            result["audio"] = base64.b64encode(result["audio"]).decode("ascii")
                        self._reply(200, result)
                    except ValueError as exc:
                        self._reply(422, {"error": str(exc)[:160]})
                    except Exception:
                        from spidy.logging.logger import get_logger
                        get_logger(__name__).exception("Phone conversation failed")
                        self._reply(500, {"error": "Spidy could not answer. Check the laptop voice status and try again."})
                    return

                if self.path in ("/v1/voice", "/v1/turn"):
                    call_id = self.headers.get("X-Spidy-Call-ID", "")
                    sample_rate = self.headers.get("X-Spidy-Sample-Rate", "")
                    with hub._condition:
                        active = hub._call
                        call_is_active = bool(
                            active and active["call_id"] == call_id and active["state"] == "answered"
                        )
                    if not call_is_active or not re.fullmatch(r"[0-9a-f]{32}", call_id):
                        self._reply(409, {"error": "no active call"})
                        return
                    if sample_rate != "16000":
                        self._reply(400, {"error": "unsupported audio format"})
                        return
                    try:
                        size = int(self.headers.get("Content-Length", "0"))
                    except ValueError:
                        self._reply(400, {"error": "invalid audio size"})
                        return
                    if size <= 0 or size > _MAX_AUDIO_BODY or size % 2:
                        self._reply(413, {"error": "audio must be a mono 16 kHz recording under 30 seconds"})
                        return
                    if hub._voice_turn_handler is None:
                        self._reply(503, {"error": "Spidy voice processing is unavailable"})
                        return
                    audio = self.rfile.read(size)
                    if len(audio) != size:
                        self._reply(400, {"error": "incomplete audio recording"})
                        return
                    try:
                        with hub._voice_turn_lock:
                            with hub._condition:
                                if not hub._call or hub._call["state"] != "answered" or hub._call["call_id"] != call_id:
                                    self._reply(409, {"error": "The call has ended."})
                                    return
                                session = str(hub._call.get("session", call_id))
                            result = hub._voice_turn_handler(audio, session)
                        response_audio = result.get("audio") if isinstance(result, dict) else result
                        if not isinstance(response_audio, bytes) or not response_audio.startswith(b"RIFF"):
                            raise RuntimeError("Spidy produced no playable audio response.")
                    except ValueError as exc:
                        self._reply(422, {"error": str(exc)[:160]})
                        return
                    except Exception:
                        from spidy.logging.logger import get_logger
                        get_logger(__name__).exception("Phone audio turn failed")
                        self._reply(500, {"error": "Spidy could not process that turn. Try speaking again."})
                        return
                    if self.path == "/v1/turn":
                        data = dict(result) if isinstance(result, dict) else {}
                        data["audio"] = base64.b64encode(response_audio).decode("ascii")
                        self._reply(200, data)
                    else:
                        self._reply_audio(response_audio)
                    return

                payload = self._read_json()
                call_id = payload.get("call_id") if payload else None
                decision = payload.get("decision") if payload else None
                if not isinstance(call_id, str) or decision not in ("answered", "declined", "hangup"):
                    self._reply(400, {"error": "invalid request"})
                    return
                with hub._condition:
                    active = hub._call
                    if active is None or active["call_id"] != call_id:
                        self._reply(404, {"error": "not found"})
                        return
                    if decision in ("answered", "declined") and active["state"] == "ringing":
                        active["state"] = decision
                        session = payload.get("conversation_id", "")
                        if isinstance(session, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", session):
                            active["session"] = session
                    elif decision == "hangup" and active["state"] == "answered":
                        active["state"] = "ended"
                    else:
                        self._reply(409, {"error": "call is no longer active"})
                        return
                    hub._condition.notify_all()
                self._reply(200, {"ok": True})

        self._server = ThreadingHTTPServer((self.tailscale_ip, 47831), Handler)
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def phone_url(self) -> str:
        return f"http://{self.tailscale_ip}:{self._server.server_port}"

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def start(self) -> None:
        with self._state_lock:
            if self._stopped:
                raise RuntimeError("The phone connection service is already stopped.")
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._server.serve_forever, name="spidy-phone-hub", daemon=True)
            self._thread.start()

    def set_pairing_key(self, key: str) -> None:
        normalized = "".join(key.lower().split())
        if not _KEY_RE.fullmatch(normalized):
            raise ValueError("Enter the 32-character pairing key shown in SPIDY Phone.")
        with self._condition:
            if self._pairing_key != normalized:
                self._pairing_key = normalized
                self._last_seen = 0.0

    def _poll(self) -> dict[str, object]:
        deadline = time.monotonic() + 20
        with self._condition:
            while True:
                if self._stopped:
                    return {"status": "offline"}
                active = self._call
                if active and active["state"] == "answered" and (time.monotonic() - hub_started(active) > 1800 or time.monotonic() - self._last_seen > 180):
                    active["state"] = "ended"
                    self._condition.notify_all()
                if active and active["state"] == "ringing" and not active["delivered"]:
                    active["delivered"] = True
                    return {"status": "ringing", "call_id": active["call_id"]}
                if active and active["state"] == "answered":
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return {"status": "in_call", "call_id": active["call_id"]}
                    self._condition.wait(min(remaining, 5))
                    continue
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {"status": "idle"}
                self._condition.wait(min(remaining, 5))

    def call(self, notify: Callable[[str], None], timeout: float = 35.0, announcement: str = "") -> str:
        """Wait for phone connectivity, ring once, and return its decision."""
        notify("waiting")
        online_deadline = time.monotonic() + 75
        with self._condition:
            while time.monotonic() < online_deadline:
                if self._last_seen and time.monotonic() - self._last_seen < 45:
                    break
                self._condition.wait(min(2.0, online_deadline - time.monotonic()))
            else:
                raise TimeoutError("Phone is not connected. Check SPIDY Phone's background connection and make sure Tailscale is connected on both devices.")
            if self._call is not None and self._call["state"] in ("ringing", "answered"):
                raise RuntimeError("A phone call is already in progress.")
            self._call = {"call_id": os.urandom(16).hex(), "state": "ringing", "delivered": False, "started": time.monotonic(), "announcement": announcement}
            call = self._call
            self._condition.notify_all()
            notify("ringing")
            deadline = time.monotonic() + timeout
            while call["state"] == "ringing":
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._call = None
                    self._condition.notify_all()
                    return "missed"
                self._condition.wait(remaining)
            if call["state"] == "answered":
                notify("connected")
                call_deadline = time.monotonic() + 1800
                while call["state"] == "answered":
                    remaining = call_deadline - time.monotonic()
                    if remaining <= 0:
                        call["state"] = "ended"
                        break
                    self._condition.wait(remaining)
            result = str(call["state"])
            if self._call is call:
                self._call = None
            self._condition.notify_all()
            return "ended" if result == "ended" else result

    def stop(self) -> None:
        with self._state_lock:
            if self._stopped:
                return
            self._stopped = True
            started = bool(self._thread and self._thread.is_alive())
        if started:
            self._server.shutdown()
        self._server.server_close()
        with self._condition:
            if self._call:
                self._call["state"] = "ended"
            self._condition.notify_all()


def hub_started(call: dict) -> float:
    return float(call.get("started", time.monotonic()))
