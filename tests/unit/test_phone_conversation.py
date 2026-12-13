"""Protocol, call lifecycle and speech failures, using isolated HTTP and no paid APIs."""
import base64
import http.client
import io
import json
import threading
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from http.server import ThreadingHTTPServer

from spidy.desktop import phone_call
from spidy.desktop.phone_voice import PhoneConversation
from spidy.desktop.phone_voice import phone_speech_text


def wav_bytes():
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(16000)
        wav.writeframes(np.ones(8000, dtype="<i2").tobytes())
    return output.getvalue()


async def test_phone_cancel_really_cancels_before_any_language_model():
    from spidy.core.app import SpidyCore
    core = object.__new__(SpidyCore)
    core._brain = SimpleNamespace(cancel_goal=AsyncMock(return_value=True), process=AsyncMock())
    assert await core._answer_phone_text("cancel", "phone:cloud") == "I stopped the current task."
    core._brain.cancel_goal.assert_awaited_once()
    core._brain.process.assert_not_awaited()


async def test_cancel_clears_a_goal_even_when_its_execution_context_was_lost():
    from spidy.agent.agent import AutonomousAgent
    agent=object.__new__(AutonomousAgent)
    agent._active_ctx=agent._waiting_ctx=agent._replanner=None
    goal=SimpleNamespace(goal_id="stale",description="Open way score",session_id="phone:cloud",is_terminal=False)
    agent._goal_manager=SimpleNamespace(active_goal=goal,cancel_goal=AsyncMock())
    agent._publish_brain_goal_cancelled=AsyncMock()
    assert await agent.cancel_current_goal()
    agent._goal_manager.cancel_goal.assert_awaited_once_with("stale")


async def test_phone_launch_alias_uses_direct_action_instead_of_blocked_goal(monkeypatch):
    from spidy.core.app import SpidyCore
    from spidy.brain.intent_classifier import IntentClassifier
    classify=AsyncMock(return_value=SimpleNamespace(action="launch_app"))
    monkeypatch.setattr(IntentClassifier,"classify",classify)
    core = object.__new__(SpidyCore)
    core._brain = SimpleNamespace(process=AsyncMock(return_value="Opened VS Code."),run_goal=AsyncMock())
    assert await core._answer_phone_text("Open way score.", "phone:cloud") == "Opened VS Code."
    classify.assert_awaited_once_with("Open VS Code")
    core._brain.run_goal.assert_not_awaited()


@pytest.fixture
def hub(monkeypatch):
    monkeypatch.setattr(phone_call, "ThreadingHTTPServer", lambda addr, handler: ThreadingHTTPServer(("127.0.0.1", 0), handler))
    def voice(pcm, session):
        return {"text": "hello", "reply": "Hi there", "audio": wav_bytes()}
    hub = phone_call.PhoneHub("100.64.0.1", voice,
        lambda text, sid: {"text": text, "reply": "Received " + text},
        lambda sid: {"text": "", "reply": "Hi, it's Spidy", "audio": wav_bytes()})
    hub.set_pairing_key("ab" * 16); hub.start()
    yield hub
    hub.stop()


def request(hub, path, payload=None, *, token="ab" * 16, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", hub._server.server_port, timeout=5)
    body = payload if isinstance(payload, bytes) else json.dumps(payload or {}).encode()
    conn.request("POST", path, body, {"Authorization": "Bearer " + token, **(headers or {})})
    reply = conn.getresponse(); status, data = reply.status, reply.read(); conn.close()
    return status, json.loads(data) if not data.startswith(b"RIFF") else data


def test_unauthorized_message_never_reaches_brain(hub):
    hub._message_handler = lambda *args: pytest.fail("Unauthorized caller reached Brain")
    assert request(hub, "/v1/message", {"text": "hello"}, token="wrong")[0] == 404


def test_messages_validate_content_and_conversation(hub):
    assert request(hub, "/v1/message", {"text": "  "})[0] == 400
    assert request(hub, "/v1/message", {"text": "x" * 4001})[0] == 400
    assert request(hub, "/v1/message", {"text": "hi", "conversation_id": "../bad"})[0] == 400
    code, reply = request(hub, "/v1/message", {"text": "hello", "conversation_id": "my-session"})
    assert code == 200 and reply["reply"] == "Received hello"


def test_call_greeting_voice_and_hangup(hub):
    code, result = request(hub, "/v1/call", {"conversation_id": "saved-session"})
    assert code == 200
    call_id = result["call_id"]
    assert request(hub, "/v1/call")[0] == 409
    code, greeting = request(hub, "/v1/hello", {"call_id": call_id})
    assert code == 200 and base64.b64decode(greeting["audio"]).startswith(b"RIFF")
    headers = {"X-Spidy-Call-ID": call_id, "X-Spidy-Sample-Rate": "16000"}
    code, turn = request(hub, "/v1/turn", b"\0" * 16000, headers=headers)
    assert code == 200 and turn["text"] == "hello" and turn["reply"] == "Hi there"
    assert request(hub, "/v1/voice", b"\0" * 16000, headers=headers)[1].startswith(b"RIFF")
    assert request(hub, "/v1/decision", {"call_id": call_id, "decision": "hangup"})[0] == 200
    assert request(hub, "/v1/turn", b"\0" * 16000, headers=headers)[0] == 409
    assert request(hub, "/v1/call")[0] == 200


def test_incoming_answer_keeps_desktop_call_alive_until_hangup(hub):
    request(hub, "/v1/message", {"text": "hi"})
    states, result = [], []
    ringing = threading.Event()
    connected = threading.Event()
    def notify(state):
        states.append(state)
        if state == "ringing": ringing.set()
        if state == "connected": connected.set()
    worker = threading.Thread(target=lambda: result.append(hub.call(notify)), daemon=True)
    worker.start(); assert ringing.wait(2)
    code, ring = request(hub, "/v1/poll")
    assert code == 200 and ring["status"] == "ringing"
    request(hub, "/v1/decision", {"call_id": ring["call_id"], "decision": "answered", "conversation_id": "chat-1"})
    assert connected.wait(2)
    assert worker.is_alive()
    assert hub._call["session"] == "chat-1"
    request(hub, "/v1/decision", {"call_id": ring["call_id"], "decision": "hangup"})
    worker.join(2)
    assert result == ["ended"] and "connected" in states


def test_task_callback_rings_and_delivers_result_in_real_hello_protocol(hub):
    report = 'Your website files were created. Its application tests still need to run.'
    hub._greeting_handler = lambda sid, announcement: {'text': '', 'reply': announcement, 'audio': wav_bytes()}
    request(hub, '/v1/message', {'text': 'hi'})
    ringing = threading.Event()
    worker = threading.Thread(target=lambda: hub.call(
        lambda state: ringing.set() if state == 'ringing' else None, announcement=report), daemon=True)
    worker.start()
    assert ringing.wait(2)
    _, ring = request(hub, '/v1/poll')
    request(hub, '/v1/decision', {'call_id': ring['call_id'], 'decision': 'answered'})
    code, greeting = request(hub, '/v1/hello', {'call_id': ring['call_id']})
    assert code == 200 and greeting['reply'] == report
    assert base64.b64decode(greeting['audio']).startswith(b'RIFF')
    request(hub, '/v1/decision', {'call_id': ring['call_id'], 'decision': 'hangup'})
    worker.join(2)


async def test_phone_tts_speaks_the_actual_callback_message():
    tts = SimpleNamespace(synthesize=AsyncMock(return_value=SimpleNamespace(samples=np.ones(8000), sample_rate=16000)))
    conversation = PhoneConversation(AsyncMock(), None, tts)
    reply = await conversation.greeting('task-call', 'The build failed its syntax check. Tell me how to continue.')
    assert 'failed' in reply['reply']
    assert reply['audio'].startswith(b'RIFF')
    tts.synthesize.assert_awaited_once_with(reply['reply'])


@pytest.mark.parametrize('path', [r'C:\Users\Shiva\OneDrive\Documents\Spidy Code\my_calculator.py',
                                 'C:/Users/Shiva/Documents/Spidy Code/my_calculator.py'])
async def test_phone_speaks_short_file_name_but_preserves_full_path_in_reply(path):
    tts = SimpleNamespace(synthesize=AsyncMock(return_value=SimpleNamespace(samples=np.ones(8000), sample_rate=16000)))
    conversation = PhoneConversation(AsyncMock(), None, tts)
    result = await conversation.greeting('task', f'Created {path}, checked its syntax. Application tests still need to run.')
    assert path in result['reply']
    spoken = tts.synthesize.call_args.args[0]
    assert 'C:' not in spoken and 'Users' not in spoken and 'Documents' not in spoken
    assert 'my calculator Python file' in spoken
    assert 'Application tests still need to run' in spoken


def test_phone_project_folder_and_error_paths_are_shortened_without_losing_status():
    speech = phone_speech_text(r'Created a project at C:\Users\Shiva\Documents\Spidy Code\weather_app. Its tests failed.')
    assert speech == 'Created a project at weather app. Its tests failed.'


async def test_callback_speech_is_prepared_before_answer_and_synthesized_only_once():
    tts = SimpleNamespace(synthesize=AsyncMock(return_value=SimpleNamespace(samples=np.ones(8000), sample_rate=16000)))
    conversation = PhoneConversation(AsyncMock(), None, tts)
    await conversation.prepare_greeting('Your project passed its checks. Anything else?')
    assert tts.synthesize.await_count == 1
    greeting = await conversation.greeting('task', 'Your project passed its checks. Anything else?')
    assert greeting['audio'].startswith(b'RIFF')
    assert tts.synthesize.await_count == 1
    assert not conversation._prepared_greetings


@pytest.mark.parametrize("sample_rate,body,status", [("8000", b"\0" * 16000, 400), ("16000", b"abc", 413)], ids=["wrong-rate", "odd-byte-count"])
def test_bad_audio_is_rejected(hub, sample_rate, body, status):
    _, call = request(hub, "/v1/call")
    assert request(hub, "/v1/turn", body, headers={"X-Spidy-Call-ID": call["call_id"], "X-Spidy-Sample-Rate": sample_rate})[0] == status


async def test_voice_converts_pcm_and_keeps_session_with_real_wav_encoding():
    stt = SimpleNamespace(transcribe=AsyncMock(return_value=SimpleNamespace(text="hello", is_empty=False)))
    tts = SimpleNamespace(synthesize=AsyncMock(return_value=SimpleNamespace(samples=np.ones(22050, dtype=np.float32)*.2, sample_rate=22050)))
    answer = AsyncMock(return_value="Hello back")
    conversation = PhoneConversation(answer, stt, tts)
    result = await conversation.voice(np.ones(16000, dtype="<i2").tobytes(), "persistent-chat")
    answer.assert_awaited_once_with("hello", "phone:persistent-chat")
    assert stt.transcribe.call_args.args[0].dtype == np.float32
    with wave.open(io.BytesIO(result["audio"]), "rb") as wav:
        assert wav.getnchannels() == 1 and wav.getnframes() == 22050 and wav.getsampwidth() == 2


async def test_silent_stt_never_invokes_brain_and_empty_tts_is_visible_error():
    answer = AsyncMock(return_value="Hello")
    stt = SimpleNamespace(transcribe=AsyncMock(return_value=SimpleNamespace(text="", is_empty=True)))
    tts = SimpleNamespace(synthesize=AsyncMock(return_value=SimpleNamespace(samples=np.zeros(0), sample_rate=22050)))
    conversation = PhoneConversation(answer, stt, tts)
    with pytest.raises(ValueError, match="catch"):
        await conversation.voice(b"\0"*16000, "chat")
    answer.assert_not_awaited()
    with pytest.raises(RuntimeError, match="voice"):
        await conversation.greeting("chat")


async def test_phone_reply_does_not_speak_through_laptop():
    from spidy.perception.voice.engine import VoiceEngine
    engine = object.__new__(VoiceEngine)
    engine.speak = AsyncMock()
    await engine._on_brain_response(SimpleNamespace(session_id="phone:test", response_text="Hello"))
    engine.speak.assert_not_awaited()


def test_windows_pairing_is_encrypted_and_survives_reload(tmp_path, monkeypatch):
    pytest.importorskip("win32crypt")
    path = tmp_path / "pairing.bin"
    monkeypatch.setattr(phone_call, "_pairing_path", lambda: path)
    key = "c3" * 16
    phone_call.save_pairing_key(key)
    assert key.encode() not in path.read_bytes()
    assert phone_call.load_pairing_key() == key
