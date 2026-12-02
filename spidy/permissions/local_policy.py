"""Persistent owner grants for local computer work, with a separate termination block."""
from __future__ import annotations
import json
import os
from pathlib import Path
import re

BLOCKED_REPLY = "Termination commands are disabled. I'll keep Spidy and your Windows session running."
TERMINATION_ACTIONS = frozenset({"shutdown_system", "restart_system", "close_app", "kill_process", "terminate_process", "quit_spidy", "logoff", "shutdown", "reboot"})


def policy() -> dict:
    path = Path(os.environ.get("SPIDY_CONTROL_POLICY", str(Path(os.environ.get("APPDATA", str(Path.home()))) / "Spidy" / "control_policy.json")))
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def termination_requested(text: str = "", action: str = "") -> bool:
    if not policy().get("block_termination_commands", False):
        return False
    if action in TERMINATION_ACTIONS:
        return True
    from spidy.brain.self_commands import is_quit_request
    if is_quit_request(text):
        return True
    return bool(re.search(
        r"\bshutdown(?:\.exe)?(?=\s*(?:[/;\-]|$))|\b(?:taskkill(?:\.exe)?|stop-process|stop-computer|restart-computer|terminateprocess|exitwindowsex)\b"
        r"|\b(?:reboot|poweroff|logoff)(?=\s*(?:$|[;&|]))"
        r"|\b(?:shut\s*down|power\s+off|restart|reboot|turn\s+off)\s+(?:(?:the|my|this|your)\s+)?(?:pc|computer|laptop|windows|system)\b"
        r"|\b(?:kill|terminate)\s+(?:the\s+|all\s+)?(?:process|app|program|spidy)\b"
        r"|\b(?:os\._exit|os\.kill|sys\.exit|exit-process)\s*\(|\.\s*(?:kill|terminate)\s*\(|\balt\s*[+,-]\s*f4\b", text, re.I))


def trusted_local(text: str = "", action: str = "") -> bool:
    if not policy().get("trusted_windows_access", False) or termination_requested(text, action):
        return False
    if re.search(r"\b(?:delete|erase|wipe|format|remove|upload|publish|post|tweet|comment|email|message|share|send|purchase|buy|transfer|password|firewall|antivirus|registry)\b", text, re.I):
        return False
    return action in {"create_file", "write_file", "read_file", "edit_file", "repair_code", "run_command", "run_tests", "launch_app", "open_file", "open_folder", "create_folder", "set_volume", "set_brightness"} or bool(re.search(r"\b(?:create|write|edit|fix|repair|read|open|launch|run|code|build|test|debug|decode|pip install|npm install)\b", text, re.I))
