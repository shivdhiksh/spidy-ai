"""Calls must use the real bridge, survive restart, and report actual work results."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from spidy.desktop.phone_actions import PhoneActions, parse_call_time

NOW = datetime(2026, 11, 29, 21, 17, tzinfo=timezone(timedelta(hours=5, minutes=30)))


@pytest.mark.parametrize("text", ["on 9 18 pm", "at 9:18 PM", "9.18 p.m.", "21:18"])
def test_spoken_and_typed_call_times(text):
    due = parse_call_time(text, NOW)
    assert (due.hour, due.minute, due.day) == (21, 18, 29)


def test_relative_tomorrow_and_bad_clock_times():
    assert parse_call_time("in 5 minutes", NOW) == NOW + timedelta(minutes=5)
    assert parse_call_time("at 9 pm", NOW).day == 30
    with pytest.raises(ValueError, match="passed"):
        parse_call_time("9 pm today", NOW)
    for bad in ("29:90", "13:20 PM", "in 0 minutes", "sometime later"):
        with pytest.raises(ValueError):
            parse_call_time(bad, NOW)


async def test_scheduled_call_is_persisted_restored_and_actually_dispatched(tmp_path):
    call = AsyncMock()
    path = tmp_path / "jobs.json"
    service = PhoneActions(call, AsyncMock(), AsyncMock(), path, lambda: NOW)
    reply = await service.handle("call to my phone on 9 18 pm", "default")
    assert "09:18 PM" in reply
    call.assert_not_awaited()
    await service.stop()
    restored = PhoneActions(
        call, AsyncMock(), AsyncMock(), path, lambda: NOW + timedelta(minutes=1)
    )
    await restored.start()
    await asyncio.gather(*restored.tasks.values())
    call.assert_awaited_once()
    assert list(restored.jobs.values())[0]["status"] == "ringing"


@pytest.mark.parametrize(
    "command",
    [
        "build a calculator website and call me when it is done",
        "build a calculator website and call my phone when it's done",
        "build a calculator website then call me back once you finish",
    ],
)
async def test_background_work_calls_with_actual_result_and_never_blocks_chat(tmp_path, command):
    entered, release = asyncio.Event(), asyncio.Event()
    output = tmp_path / "calculator.html"

    async def run(task, sid):
        assert "call me" not in task and "call my phone" not in task
        assert sid.startswith("background:")
        entered.set()
        await release.wait()
        output.write_text("<html>Calculator</html>")
        return f"Created {output}. Syntax checked; browser testing is still needed."

    call, announce = AsyncMock(), AsyncMock()
    service = PhoneActions(call, run, announce, tmp_path / "jobs.json")
    response = await service.handle(command, "phone:chat")
    assert "background" in response
    await entered.wait()
    assert not output.exists()
    assert await service.handle("what is a variable?", "phone:chat") is None
    call.assert_not_awaited()
    release.set()
    await asyncio.gather(*service.tasks.values())
    assert output.exists()
    spoken = call.call_args.args[0]
    assert str(output) in spoken and "testing is still needed" in spoken
    assert "anything else" in spoken.lower()


async def test_attach_callback_to_existing_job_and_report_failure_honestly(tmp_path):
    release = asyncio.Event()

    async def run(*args):
        await release.wait()
        raise RuntimeError("Project syntax check failed")

    call = AsyncMock()
    service = PhoneActions(call, run, AsyncMock(), tmp_path / "jobs.json")
    await service.handle("create a python program", "default")
    assert "will call" in await service.handle("call me when you are done", "default")
    release.set()
    await asyncio.gather(*service.tasks.values())
    assert "failed" in call.call_args.args[0]
    assert "syntax check failed" in call.call_args.args[0]
    assert list(service.jobs.values())[0]["status"] == "failed"


async def test_offline_phone_and_cancelled_schedules_never_claim_success(tmp_path):
    call = AsyncMock(side_effect=RuntimeError("Phone is not connected"))
    service = PhoneActions(call, AsyncMock(), AsyncMock(), tmp_path / "jobs.json", lambda: NOW)
    assert "could not start" in await service.handle("please call my phone", "default")
    await service.handle("call me in 5 minutes", "default")
    assert "Cancelled 1" in await service.handle("cancel scheduled calls", "default")
    await service.stop()
    assert call.await_count == 1
    assert json.loads(service.path.read_text())[0]["status"] == "cancelled"


async def test_interrupted_work_is_not_reported_complete_or_reexecuted(tmp_path):
    path = tmp_path / "jobs.json"
    path.write_text(
        json.dumps([dict(id="old", kind="work", status="running", task="build an app")])
    )
    work, call = AsyncMock(), AsyncMock()
    service = PhoneActions(call, work, AsyncMock(), path)
    await service.start()
    assert service.jobs["old"]["status"] == "interrupted"
    work.assert_not_awaited()
    call.assert_not_awaited()


async def test_closing_dashboard_preserves_delegated_background_work():
    from types import SimpleNamespace

    from spidy.core.app import SpidyCore

    core = object.__new__(SpidyCore)
    core._brain = SimpleNamespace(_phone_actions=SimpleNamespace(has_work=lambda: True))
    core._voice_controller = None
    core._halt_activity = AsyncMock()
    await core._on_ui_closed(None)
    core._halt_activity.assert_not_awaited()


async def test_cancel_background_work_stops_real_execution_and_callback(tmp_path):
    entered = asyncio.Event()

    async def run(*args):
        entered.set()
        await asyncio.Event().wait()

    call = AsyncMock()
    service = PhoneActions(call, run, AsyncMock(), tmp_path / "jobs.json")
    await service.handle("create a python program and call me when done", "default")
    await entered.wait()
    assert await service.cancel_work()
    assert not service.has_work()
    call.assert_not_awaited()


async def test_brain_and_phone_route_scheduled_call_before_language_model(tmp_path):
    from spidy.brain.brain import Brain
    from spidy.config.manager import ReasoningConfig
    from spidy.core.app import SpidyCore
    from spidy.core.event_bus import EventBus
    from spidy.skills.registry import SkillRegistry

    bus = EventBus()
    bus.set_loop(asyncio.get_running_loop())
    llm = AsyncMock()
    brain = Brain(bus, ReasoningConfig(), SkillRegistry(), llm_client=llm)
    await brain.start()
    brain._phone_actions = PhoneActions(
        AsyncMock(), brain.run_goal, AsyncMock(), tmp_path / "jobs.json", lambda: NOW
    )
    core = object.__new__(SpidyCore)
    core._brain = brain
    reply = await core._answer_phone_text("call to my phone on 9 18 pm", "phone:test")
    assert "09:18 PM" in reply
    llm.complete.assert_not_awaited()
    await brain.stop()
