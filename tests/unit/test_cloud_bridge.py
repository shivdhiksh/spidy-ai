from unittest.mock import AsyncMock

import pytest

from spidy.desktop.cloud_bridge import CloudLaptopBridge, cloud_url


@pytest.mark.parametrize(
    "value",
    [
        "http://spidy.account.workers.dev",
        "https://evil.example",
        "https://user:password@spidy.account.workers.dev",
        "https://spidy.account.workers.dev?token=bad",
    ],
)
def test_cloud_address_rejects_insecure_or_unexpected_destinations(value):
    with pytest.raises(ValueError):
        cloud_url(value)


async def test_cloud_command_uses_the_same_phone_to_laptop_pipeline():
    answer = AsyncMock(return_value="Opened Notepad.")
    bridge = CloudLaptopBridge("https://spidy.account.workers.dev", answer)
    bridge.post = AsyncMock(return_value={"ok": True})
    await bridge._execute({"id": "task", "request": "open notepad"})
    answer.assert_awaited_once_with("open notepad", "phone:cloud")
    bridge.post.assert_awaited_once_with(
        "/v1/laptop/result", {"id": "task", "result": "Opened Notepad."}
    )


async def test_cloud_call_only_confirms_after_the_phone_polls_it():
    bridge = CloudLaptopBridge("https://spidy.account.workers.dev", AsyncMock())
    bridge.post = AsyncMock(side_effect=[{"call_id": "call"}, {"state": "ringing", "delivered": 1}])
    await bridge.notify("The project is ready.")
    assert bridge.post.await_count == 2


async def test_cloud_command_failure_is_reported_truthfully():
    bridge = CloudLaptopBridge(
        "https://spidy.account.workers.dev", AsyncMock(side_effect=RuntimeError("File not found"))
    )
    bridge.post = AsyncMock()
    await bridge._execute({"id": "task", "request": "fix file"})
    assert "failed" in bridge.post.call_args.args[1]["result"]
