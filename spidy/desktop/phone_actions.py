"""Real scheduled calls and background work, persisted locally without paid services."""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import re
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from spidy.logging.logger import get_logger

log = get_logger(__name__)
_IN_WORK = contextvars.ContextVar("spidy_background_work", default=False)


def in_background_work() -> bool:
    return _IN_WORK.get()


_CALL = r"call\s+(?:to\s+)?(?:me(?:\s+back)?(?:\s+on\s+(?:my\s+)?(?:phone|mobile))?|my\s+(?:phone|mobile)|(?:spidy\s+)?phone)"
_DONE = r"(?:when|once|after)\s+(?:(?:it|you|(?:the\s+)?(?:work|task|project))\s+)?(?:is\s+|are\s+|have\s+|has\s+|it[’\x27]?s\s+|you[’\x27]re\s+)?(?:done|finish(?:ed)?|complete(?:d)?|ready)"


def parse_call_time(text: str, now: datetime) -> datetime:
    """Accept spoken clock times (including 'on 9 18 pm') and relative durations."""
    text = text.lower().strip(" .,!?")
    relative = re.search(r"\bin\s+(\d+)\s*(seconds?|minutes?|hours?)\b", text)
    if relative:
        count = int(relative[1])
        if not 0 < count <= 10080:
            raise ValueError("Choose a positive call delay of up to 10,080 units.")
        unit = (
            1
            if relative[2].startswith("second")
            else 60
            if relative[2].startswith("minute")
            else 3600
        )
        return now + timedelta(seconds=count * unit)
    clock = re.fullmatch(
        r"(?:(?:at|on|by)\s+)?(?:(today|tomorrow)\s+)?(\d{1,2})"
        r"(?:(?:[:. ]\s*)(\d{2}))?\s*(a\.?\s*m\.?|p\.?\s*m\.?)?"
        r"(?:\s+(today|tomorrow))?",
        text,
    )
    if not clock:
        raise ValueError(
            "Tell me a time, for example “call my phone at 9:18 PM” or “in 5 minutes”."
        )
    hour, minute = int(clock[2]), int(clock[3] or 0)
    meridian = re.sub(r"[^apm]", "", clock[4] or "")
    if minute > 59 or (meridian and not 1 <= hour <= 12) or (not meridian and hour > 23):
        raise ValueError("That clock time is not valid.")
    if meridian:
        hour = hour % 12 + (12 if meridian == "pm" else 0)
    date = clock[1] or clock[5]
    due = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if date == "tomorrow":
        due += timedelta(days=1)
    elif due <= now:
        if date == "today":
            raise ValueError(
                "That time has already passed today. Say tomorrow if you want the next day."
            )
        due += timedelta(days=1)
    return due


class PhoneActions:
    def __init__(self, request_call, run_work, announce, path: Path | None = None, now=None):
        self.request_call, self.run_work, self.announce = request_call, run_work, announce
        self.path = (
            path or Path(os.environ.get("APPDATA", str(Path.home()))) / "Spidy" / "phone_jobs.json"
        )
        self.now = now or (lambda: datetime.now().astimezone())
        self.jobs: dict[str, dict] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self._work_lock = asyncio.Lock()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(list(self.jobs.values())[-100:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def _launch(self, job, coroutine):
        task = asyncio.create_task(coroutine, name="spidy-phone-job-" + job["id"])
        self.tasks[job["id"]] = task
        task.add_done_callback(lambda done, key=job["id"]: self.tasks.pop(key, None))

    async def start(self):
        if self.path.exists():
            try:
                self.jobs = {j["id"]: j for j in json.loads(self.path.read_text(encoding="utf-8"))}
            except (OSError, ValueError, KeyError, TypeError) as exc:
                log.warning("Could not restore phone jobs: {e}", e=exc)
        for job in list(self.jobs.values()):
            if job["kind"] == "call" and job["status"] == "scheduled":
                self._launch(job, self._scheduled_call(job))
            elif job["status"] in ("queued", "running", "calling"):
                job["status"] = "interrupted"
                job["result"] = (
                    "Spidy restarted before this operation finished. It was not marked complete."
                )
        self._save()

    async def stop(self):
        pending = list(self.tasks.values())
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._save()

    def has_work(self):
        return any(
            j["kind"] == "work" and j["status"] in ("queued", "running") for j in self.jobs.values()
        )

    async def cancel_work(self):
        pending = []
        for job in self.jobs.values():
            if job["kind"] == "work" and job["status"] in ("queued", "running"):
                job["status"] = "cancelled"
                if task := self.tasks.get(job["id"]):
                    task.cancel()
                    pending.append(task)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._save()
        return bool(pending)

    def _new(self, kind, **fields):
        job = dict(id=uuid.uuid4().hex[:12], kind=kind, created=self.now().isoformat(), **fields)
        self.jobs[job["id"]] = job
        self._save()
        return job

    async def handle(self, text: str, session: str) -> str | None:
        if _IN_WORK.get():
            return None
        from spidy.brain.quick_actions import normalize

        clean = normalize(text)
        low = clean.lower()
        if re.fullmatch(
            r"(?:please\s+)?cancel\s+(?:my\s+|the\s+|all\s+)?(?:scheduled\s+)?(?:phone\s+)?calls?",
            low,
        ):
            count = 0
            for job in self.jobs.values():
                if job["kind"] == "call" and job["status"] == "scheduled":
                    job["status"] = "cancelled"
                    if task := self.tasks.get(job["id"]):
                        task.cancel()
                    count += 1
            self._save()
            return f"Cancelled {count} scheduled call(s)."
        if re.search(
            r"\b(?:task|project|work|call)\s+(?:status|progress)\b|\bwhat are you working on\b", low
        ):
            jobs = list(self.jobs.values())[-3:]
            return (
                " ".join(
                    f"{j.get('task', 'Phone call')}: {j['status']}. {j.get('result', '')[:500]}"
                    for j in jobs
                )
                or "No background work or calls are queued."
            )

        completion = re.search(r"\b" + _CALL + r"\s+(?:back\s+)?" + _DONE + r"\s*$", low)
        wants_callback = completion is not None
        work = clean[: completion.start()].strip(" ,.;") if completion else clean
        work = re.sub(r"\s+(?:and|then|and then|also|please)$", "", work, flags=re.I).strip()
        if completion and not work:
            active = next(
                (
                    j
                    for j in reversed(list(self.jobs.values()))
                    if j["kind"] == "work" and j["status"] in ("running", "queued")
                ),
                None,
            )
            if active is None:
                return "There is no background task running. Tell me what to work on and say “call me when it is done”."
            active["call_when_done"] = True
            self._save()
            return "I will call your Spidy Phone with the result when the current work finishes."

        call = re.fullmatch(r"(?:please\s+)?" + _CALL + r"(?:\s+(.*))?", low)
        if call and not completion:
            when = (call[1] or "now").strip()
            if when in ("now", "please", "right now"):
                try:
                    await self.request_call(
                        "Hi, it's Spidy. You asked me to call. What can I do for you?"
                    )
                    return "Your Spidy Phone is ringing."
                except Exception as exc:
                    return f"I could not start the call: {exc}"
            try:
                due = parse_call_time(when, self.now())
            except ValueError as exc:
                return str(exc)
            job = self._new(
                "call",
                status="scheduled",
                due=due.isoformat(),
                announcement="Hi, it's Spidy. This is the call you scheduled. What can I help you with?",
            )
            self._launch(job, self._scheduled_call(job))
            return f"I will call your Spidy Phone on {due.strftime('%A, %d %B at %I:%M %p')}. Keep the laptop awake and both devices connected to Tailscale."

        from spidy.brain.coding_tasks import is_repair_request
        from spidy.brain.quick_actions import parse_code_request

        project = re.search(
            r"\b(?:build|create|develop)\b.{0,60}\b(?:project|application)\b", work, re.I
        )
        if wants_callback or parse_code_request(work) or is_repair_request(work) or project:
            job = self._new(
                "work", status="queued", task=work, session=session, call_when_done=wants_callback
            )
            self._launch(job, self._work(job))
            suffix = (
                " I will call your Spidy Phone with the result."
                if wants_callback
                else " You can keep talking to me, or ask me to call when it is done."
            )
            return f"I am working on that in the background.{suffix}"
        return None

    async def _scheduled_call(self, job):
        try:
            due = datetime.fromisoformat(job["due"])
            delay = (due - self.now()).total_seconds()
            if delay < -12 * 3600:
                job["status"] = "missed"
                job["result"] = "The laptop was unavailable at the scheduled time."
                return
            # Short sleeps let wall-clock changes and resume from sleep take effect.
            while (delay := (due - self.now()).total_seconds()) > 0:
                await asyncio.sleep(min(delay, 30))
            job["status"] = "calling"
            self._save()
            await self.request_call(job["announcement"])
            job["status"] = "ringing"
            log.info("Scheduled phone call is ringing | job={id}", id=job["id"])
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            job["status"], job["result"] = "call_failed", str(exc)
            await self.announce(f"I could not make the scheduled phone call: {exc}")
        finally:
            self._save()

    async def _work(self, job):
        token = _IN_WORK.set(True)
        try:
            async with self._work_lock:
                job["status"] = "running"
                self._save()
                result = await self.run_work(job["task"], "background:" + job["id"])
            job["result"] = result or "No completion result was returned. Please check the task."
            # A result may contain a failure or clarification: never invent a success claim.
            job["status"] = "reported"
            self._save()
            await self.announce("Task update: " + job["result"])
            if job["call_when_done"]:
                spoken = re.sub(
                    r"```[\s\S]*?```", "The code is saved in the project.", job["result"]
                )
                spoken = re.sub(r"[*#`]+", "", spoken)[:1400]
                try:
                    await self.request_call(
                        "Hi, it's Spidy. Here is the update on your task. "
                        + spoken
                        + " Is there anything else you would like me to do on your laptop?"
                    )
                    job["call_status"] = "ringing"
                except Exception as exc:
                    job["call_status"] = "failed"
                    job["call_error"] = str(exc)
                    await self.announce(
                        f"The task result is saved, but I could not call your phone: {exc}"
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            job["status"], job["result"] = "failed", str(exc)
            await self.announce(f"The background task failed: {exc}")
            if job["call_when_done"]:
                try:
                    await self.request_call(
                        "Hi, it's Spidy. Your task failed: "
                        + str(exc)[:900]
                        + ". Please tell me how you would like to continue."
                    )
                except Exception as call_exc:
                    job["call_error"] = str(call_exc)
        finally:
            _IN_WORK.reset(token)
            self._save()
