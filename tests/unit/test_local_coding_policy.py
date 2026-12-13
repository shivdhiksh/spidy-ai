import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from spidy.permissions.local_policy import termination_requested, trusted_local
from spidy.brain.coding_tasks import decode_request, repair_file, source_path


@pytest.fixture(autouse=True)
def owner_policy(tmp_path, monkeypatch):
    policy=tmp_path / "policy.json"
    policy.write_text(json.dumps({"trusted_windows_access":True,"block_termination_commands":True}))
    monkeypatch.setenv("SPIDY_CONTROL_POLICY",str(policy))


@pytest.mark.parametrize("command", ["shutdown /s /t 0", "Stop-Process -Name python", "terminate Spidy", "restart my laptop", "taskkill /f /im chrome.exe", "Turn off the computer", "os.kill(123, 9)", "process.terminate()"])
def test_termination_commands_are_blocked(command):
    assert termination_requested(command)


def test_coding_allowed_and_external_actions_not_preapproved():
    assert trusted_local("fix this Python code")
    assert trusted_local("run npm install")
    assert not trusted_local("upload this file")
    assert not trusted_local("delete my project")
    assert not trusted_local("run taskkill /f /im python.exe")
    assert termination_requested(action="close_app")
    assert not termination_requested("fix the shutdown button label in this website")


def test_decode_does_not_execute_content():
    assert decode_request("decode base64: aGVsbG8=") == "Decoded text:\nhello"
    assert decode_request("decode hex 6869") == "Decoded text:\nhi"
    assert "isn't valid" in decode_request("decode base64 invalid!?")


async def test_real_file_repair_backups_and_syntax_check(tmp_path):
    file=tmp_path / "example.py";file.write_text("print('broken'\n")
    llm=SimpleNamespace(complete=AsyncMock(return_value=SimpleNamespace(success=True,text="```python\nprint('fixed')\n```")))
    reply,ok=await repair_file(llm,file,"Fix the missing parenthesis")
    assert ok and "syntax check passed" in reply
    assert file.read_text() == "print('fixed')\n"
    assert next(tmp_path.glob("*.bak")).read_text() == "print('broken'\n"


async def test_invalid_patches_and_missing_file_never_claim_success(tmp_path):
    file=tmp_path / "example.py";file.write_text("print('original')\n")
    llm=SimpleNamespace(complete=AsyncMock(return_value=SimpleNamespace(success=True,text="print(\n")))
    reply,ok=await repair_file(llm,file,"Fix the bug")
    assert not ok and "three attempts" in reply
    assert file.read_text() == "print('original')\n"
    assert llm.complete.await_count == 3
    assert not (await repair_file(llm,tmp_path/"absent.py","fix it"))[1]


def test_quoted_file_path_with_spaces(tmp_path):
    path=tmp_path / "my source.py"
    assert source_path(f'fix the bug in "{path}"') == path.resolve()


async def test_brain_does_not_quit_or_schedule_termination():
    from spidy.brain.brain import Brain
    from spidy.config.manager import ReasoningConfig
    from spidy.core.event_bus import EventBus
    from spidy.skills.registry import SkillRegistry
    brain=Brain(EventBus(),ReasoningConfig(),SkillRegistry())
    await brain.start()
    try:
        reply=await brain.run_goal("terminate Spidy")
        assert "Termination commands are disabled" in reply
        assert getattr(brain,"_quit_task",None) is None
    finally:
        await brain.stop()
