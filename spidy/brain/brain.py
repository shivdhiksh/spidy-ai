"""
Brain — Central Cognitive Kernel
==================================
The Brain is the top-level orchestrator of Spidy's intelligence layer.

It coordinates the full pipeline:
    utterance
      → ContextResolver.resolve()        [V2: pronoun/reference resolution]
      → IntentClassifier.classify()
      → DecisionEngine.decide()
      → Planner.plan()
      → ToolRouter.execute()             [V2: retry, proactive, progress]
      → ResponseComposer.compose()       [V2: natural language responses]
      → response_text

Architecture (V2.0 — JARVIS Experience)
-----------------------------------------
    Brain
    ├── ContextResolver       resolve "it"/"that" → concrete entity [NEW V2]
    ├── IntentClassifier      classify raw utterance → Intent (compound-aware)
    ├── ConversationManager   rolling context window + session lifecycle
    ├── DecisionEngine        Intent + context → Decision (SKILL / LLM / CLARIFY)
    ├── Planner               Decision → Plan (multi-step capable) [UPGRADED V2]
    ├── ToolRouter            Plan → ToolResult(s) with retry + proactive [UPGRADED V2]
    ├── ResponseComposer      ToolResult(s) → natural language text [NEW V2]
    └── AutonomousAgent       Goal → Tasks → Execution loop [NEW M13]

Lifelong Companion extension points
------------------------------------
The Brain accepts three optional interface slots for future milestones:

    memory   (MemoryInterface)    — long-term episodic recall, M6
    knowledge (KnowledgeInterface) — document RAG, knowledge graph, M8+
    learning  (LearningInterface)  — preferences, habits, feedback, M9+

Event subscription
------------------
Brain.start() subscribes to "voice.user_spoke" events on the EventBus.
When the VoiceEngine detects a command, it publishes that event; the Brain
processes it and publishes "brain.response_ready" for TTS + UI.

Usage
-----
    brain = Brain(
        bus=bus,
        config=settings.reasoning,
        skill_registry=registry,
        llm_client=LLMClientFactory.build(settings.reasoning),
    )
    await brain.start()
    # Brain is now listening on EventBus
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from spidy.brain.context_resolver import ContextResolver
from spidy.brain.conversation_manager import ConversationManager
from spidy.brain.decision_engine import DecisionEngine
from spidy.brain.events import BrainContextResolvedEvent, BrainResponseReadyEvent
from spidy.brain.intent_classifier import IntentClassifier
from spidy.brain.planner import Planner
from spidy.brain.response_composer import ResponseComposer
from spidy.brain.tool_router import ToolRouter
from spidy.brain.types import TurnRole
from spidy.logging.logger import get_logger

if TYPE_CHECKING:
    from spidy.agent.agent import AutonomousAgent
    from spidy.brain.interfaces import KnowledgeInterface, LearningInterface, MemoryInterface, VisionInterface
    from spidy.config.manager import BrainConfig, ReasoningConfig
    from spidy.core.event_bus import EventBus
    from spidy.llm.client import BaseLLMClient
    from spidy.skills.registry import SkillRegistry

log = get_logger(__name__)

_UNKNOWN_SESSION = "default"
_SILENCE_RESPONSE = ""          # Empty → no TTS output for noop steps


class Brain:
    """
    Central cognitive kernel of Spidy.

    Parameters
    ----------
    bus:
        Application EventBus. Brain subscribes to voice events here.
    config:
        Reasoning / Brain configuration (from SpidyConfig.reasoning or .brain).
    skill_registry:
        All registered Skills. Passed to DecisionEngine + ToolRouter.
    llm_client:
        LLM backend for open-ended answers. May be None (LLM disabled).
    memory:
        Optional MemoryInterface (Milestone 6). None = short context only.
    knowledge:
        Optional KnowledgeInterface (Milestone 8+). None = no RAG.
    learning:
        Optional LearningInterface (Milestone 9+). None = no personalisation.
    user_name:
        The user's name for personalised responses.
    """

    def __init__(
        self,
        bus: "EventBus",
        config: "ReasoningConfig",
        skill_registry: "SkillRegistry",
        llm_client: "BaseLLMClient | None" = None,
        memory: "MemoryInterface | None" = None,
        knowledge: "KnowledgeInterface | None" = None,
        learning: "LearningInterface | None" = None,
        vision: "VisionInterface | None" = None,
        user_name: str = "User",
    ) -> None:
        self._bus = bus
        self._config = config
        self._registry = skill_registry
        self._llm = llm_client
        self._user_name = user_name

        # Companion interface slots (filled by future milestones)
        self._memory = memory
        self._knowledge = knowledge
        self._learning = learning
        self._vision = vision
        from spidy.brain.study import StudySession
        self._study = StudySession()           # PDF study mode (see spidy.brain.study)

        # Internal components
        self._classifier = IntentClassifier()
        self._conversation = ConversationManager(bus=bus)
        self._decision_engine = DecisionEngine(
            skill_registry=skill_registry,
            memory=memory,
        )
        self._planner = Planner(knowledge=knowledge)
        self._router = ToolRouter(
            bus=bus,
            skill_registry=skill_registry,
            llm_client=llm_client,
            learning=learning,
        )

        # V2.0 new components
        self._context_resolver = ContextResolver()
        self._response_composer = ResponseComposer()

        # M13: Autonomous agent (lazily injected via attach_agent)
        self._agent: "AutonomousAgent | None" = None

        self._running = False
        self._phone_actions = None

    # ── Lifecycle ──────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the Brain and subscribe to EventBus events."""
        if self._running:
            return

        self._running = True

        # Start a default session
        await self._conversation.start_session(session_id=_UNKNOWN_SESSION)

        # Subscribe to VoiceEngine utterance events
        self._bus.subscribe("voice.user_spoke", self._on_user_spoke)

        log.info(
            "Brain started | LLM={llm} | memory={mem} | knowledge={know} | learning={learn} | vision={vis}",
            llm="enabled" if self._llm else "disabled",
            mem="enabled" if self._memory else "disabled",
            know="enabled" if self._knowledge else "disabled",
            learn="enabled" if self._learning else "disabled",
            vis="enabled" if self._vision else "disabled",
        )

    async def stop(self) -> None:
        """Stop the Brain, unsubscribe, and end the session."""
        if not self._running:
            return

        self._running = False
        if self._phone_actions is not None:
            await self._phone_actions.stop()
        self._bus.unsubscribe("voice.user_spoke", self._on_user_spoke)
        await self._conversation.end_session()
        log.info("Brain stopped.")

    # ── Primary processing method ──────────────────────────────────────────

    async def _study_screen_look(self, utterance: str) -> str:
        """Studying: glance at the screen (OCR, ~1 s) to know the page you're on and what "this" is."""
        if not self._study.is_question(utterance) or self._vision is None:
            return ""
        reader = getattr(self._vision, "read_screen_text", None)
        if reader is None:
            return ""
        try:
            res = await asyncio.wait_for(reader(), timeout=2.5)
        except Exception:  # noqa: BLE001 -- the document alone still answers the question
            return ""
        text = getattr(res, "text", "") or ""
        self._study.note_screen_text(text)
        import re as _re
        if _re.search(r"\b(this|it|here|screen|that|above|below|highlighted)\b", utterance, _re.I):
            return text[:2500]
        return ""

    async def process(
        self,
        utterance: str,
        session_id: str | None = None,
    ) -> str:
        """
        Process a user utterance through the full Brain pipeline.

        V2.0 pipeline:
        1. Context resolution ("it" → "VS Code")
        2. Intent classification (compound-aware)
        3. Decision engine
        4. Multi-step planning
        5. Memory recall
        6. Tool execution (with retry + proactive checks + progress events)
        7. Natural language response composition
        8. Memory storage

        Latency instrumentation
        -----------------------
        Every pipeline stage is timed individually and logged at INFO
        level as a structured breakdown.  This makes it possible to
        identify exactly which stage is responsible for high end-to-end
        latency without guessing.

        Parameters
        ----------
        utterance:
            The user's raw text input.
        session_id:
            Override session ID. Defaults to the current active session.

        Returns
        -------
        str
            The response text to be spoken (TTS) and displayed (UI).
            Empty string if there is nothing to say (e.g. noop).
        """
        from spidy.brain.events import (
            BrainContextResolvedEvent,
            BrainProcessingStartedEvent,
            BrainResponseReadyEvent,
        )

        sid = session_id or self._conversation.session_id

        log.info(
            "Processing utterance: '{utt}' | session={sid}",
            utt=utterance[:80],
            sid=sid,
        )

        await self._bus.publish(BrainProcessingStartedEvent(
            session_id=sid,
            utterance=utterance,
        ))

        _pipeline_start = time.monotonic()

        from spidy.permissions.local_policy import termination_requested, BLOCKED_REPLY
        if termination_requested(utterance):
            await self._bus.publish(BrainResponseReadyEvent(session_id=sid, response_text=BLOCKED_REPLY, decision_mode="owner_policy"))
            return BLOCKED_REPLY
        if self._phone_actions is not None:
            phone_reply = await self._phone_actions.handle(utterance, sid)
            if phone_reply is not None:
                self._conversation.add_turn(TurnRole.USER, utterance)
                self._conversation.add_turn(TurnRole.ASSISTANT, phone_reply)
                await self._bus.publish(BrainResponseReadyEvent(session_id=sid, response_text=phone_reply, decision_mode="phone_action"))
                return phone_reply
        from spidy.brain.coding_tasks import decode_request, is_repair_request, source_path, repair_file
        coding_reply = decode_request(utterance)
        if coding_reply is None and is_repair_request(utterance):
            path = source_path(utterance)
            if path is None:
                coding_reply = "Give me the full source-file path and describe the bug or paste its error. I'll edit the file, keep a backup, and check the change."
            else:
                coding_reply, _ = await repair_file(self._llm, path, utterance)
        if coding_reply is not None:
            self._conversation.add_turn(TurnRole.USER, utterance)
            self._conversation.add_turn(TurnRole.ASSISTANT, coding_reply)
            await self._bus.publish(BrainResponseReadyEvent(session_id=sid, response_text=coding_reply, decision_mode="coding"))
            return coding_reply

        # ── Step -1: commands addressed to Spidy itself ("close yourself") ──
        from spidy.brain.self_commands import QUIT_FAREWELL, is_quit_request
        if is_quit_request(utterance):
            log.info("Brain: quit request recognised: '{utt}'", utt=utterance[:80])
            await self._bus.publish(BrainResponseReadyEvent(
                session_id=sid, response_text=QUIT_FAREWELL, decision_mode="self_command",
            ))
            self._quit_task = asyncio.create_task(self._quit_after_farewell())
            return QUIT_FAREWELL

        # "Close yourself": hide and stop, but keep listening for the wake word (like a phone assistant).
        from spidy.brain.self_commands import DISMISS_REPLY, is_dismiss_request
        if is_dismiss_request(utterance):
            log.info("Brain: dismiss request recognised: '{utt}'", utt=utterance[:80])
            await self._bus.publish(BrainResponseReadyEvent(
                session_id=sid, response_text=DISMISS_REPLY, decision_mode="self_command",
            ))
            self._dismiss_task = asyncio.create_task(self._dismiss_after_reply())
            return DISMISS_REPLY

        # Who made Spidy: always the same answer, never the model's (it would name the API provider).
        from spidy.brain.self_commands import CREATOR_REPLY, is_creator_question
        if is_creator_question(utterance):
            log.info("Brain: creator question answered deterministically: '{utt}'", utt=utterance[:80])
            await self._bus.publish(BrainResponseReadyEvent(
                session_id=sid, response_text=CREATOR_REPLY, decision_mode="self_command",
            ))
            return CREATOR_REPLY

        # Study mode: "read this pdf", "attach pdf <path>", "close the pdf".
        study_reply = self._study.try_command(utterance)
        if study_reply:
            self._conversation.add_turn(TurnRole.USER, utterance)
            self._conversation.add_turn(TurnRole.ASSISTANT, study_reply)
            await self._bus.publish(BrainResponseReadyEvent(
                session_id=sid, response_text=study_reply, decision_mode="study",
            ))
            return study_reply

        # Everyday tasks (sites, search, weather, timers, files, screen, memory) done directly and reliably.
        quick = (None if self._study.is_question(utterance)          # studying: questions go to the tutor
                 else await self._quick_actions().try_handle(utterance))
        if quick is not None and quick.reply:
            self._conversation.add_turn(TurnRole.USER, utterance)
            self._conversation.add_turn(TurnRole.ASSISTANT, quick.reply)
            await self._bus.publish(BrainResponseReadyEvent(
                session_id=sid, response_text=quick.reply, decision_mode="quick_action",
            ))
            return quick.reply
        if quick is not None and quick.rewrite:
            utterance = quick.rewrite          # e.g. clipboard code attached for the language model
        if quick is not None and quick.code:
            reply = await self._write_code_file(*quick.code)
            if reply:
                self._conversation.add_turn(TurnRole.USER, utterance)
                self._conversation.add_turn(TurnRole.ASSISTANT, reply)
                await self._bus.publish(BrainResponseReadyEvent(
                    session_id=sid, response_text=reply, decision_mode="quick_action",
                ))
                return reply

        # ── Step 0: Check if an autonomous goal is waiting for user input ───
        if self._agent is not None and self._agent.has_waiting_goal():
            log.info("Brain: routing input to resume paused autonomous goal.")
            agent_response = await self._agent.resume_with_user_input(utterance)
            await self._bus.publish(BrainResponseReadyEvent(
                session_id=sid,
                response_text=agent_response,
                intent="autonomous_goal_resumed",
                stage_latencies_ms={"resume_ms": (time.monotonic() - _pipeline_start) * 1000},
                total_latency_ms=(time.monotonic() - _pipeline_start) * 1000,
            ))
            return agent_response

        # ── Step 1: Context resolution ──────────────────────────────────────
        #
        # Resolve pronouns and references ("it", "that", "the file") against
        # the conversation history before anything else.
        _t0 = time.monotonic()
        entity_turns = self._conversation.get_entity_history(max_turns=10)
        resolution = self._context_resolver.resolve(utterance, entity_turns)
        resolved_utterance = resolution.utterance
        _t_context = (time.monotonic() - _t0) * 1000

        if resolution.was_resolved:
            log.debug(
                "ContextResolver: '{orig}' → '{res}'",
                orig=utterance[:60],
                res=resolved_utterance[:60],
            )
            await self._bus.publish(BrainContextResolvedEvent(
                session_id=sid,
                context_data={
                    "original": utterance,
                    "resolved": resolved_utterance,
                    "refs": [
                        {"original": r.original, "resolved": r.resolved}
                        for r in resolution.resolved_refs
                    ],
                },
            ))

        # ── Step 2: Classify intent first ───────────────────────────────────
        #
        # We classify on the RESOLVED utterance but store the ORIGINAL as the
        # conversation text (so conversation history reads naturally).
        _t0 = time.monotonic()
        intent = await self._classifier.classify(resolved_utterance)
        if self._study.is_question(utterance):            # studying: always the tutor (LLM + document)
            from spidy.brain.types import Intent
            intent = Intent(action="chat", confidence=1.0, raw_utterance=utterance, source="study")
        _t_intent = (time.monotonic() - _t0) * 1000

        # ── Step 3: Add user turn with intent attached ───────────────────────
        #
        # Add once with intent so ContextResolver can see entities in future turns.
        self._conversation.add_turn(TurnRole.USER, utterance, intent=intent)

        # ── Step 4: Decide ──────────────────────────────────────────────────
        _t0 = time.monotonic()
        decision = await self._decision_engine.decide(intent, session_id=sid)
        _t_decision = (time.monotonic() - _t0) * 1000

        # ── Step 6: Recall relevant memories ───────────────────────────────
        _t0 = time.monotonic()
        memory_context = ""
        if self._memory is not None:
            try:
                recalled = await self._memory.recall(utterance, session_id=sid, limit=3)
                if recalled:
                    memory_context = "\n".join(
                        f"[Memory] {m.get('content', '')[:200]}" for m in recalled
                    )
            except Exception as exc:  # noqa: BLE001
                log.warning("Brain: memory recall failed (non-fatal): {exc}", exc=exc)
        _t_memory = (time.monotonic() - _t0) * 1000

        # ── Step 7: Plan ────────────────────────────────────────────────────
        _t0 = time.monotonic()
        plan = await self._planner.plan(
            decision=decision,
            session_id=sid,
            conversation_context=(
                self._conversation.get_summary()
                + (f"\n\nRelevant memories:\n{memory_context}" if memory_context else "")
            ),
        )
        _t_plan = (time.monotonic() - _t0) * 1000

        # ── Step 8: Build LLM messages ──────────────────────────────────────
        llm_messages = self._conversation.get_llm_messages(include_system=True)
        from spidy.llm.client import LLMMessage
        typed_messages = [
            LLMMessage(role=m["role"], content=m["content"])
            for m in llm_messages
        ]
        # Study mode: the relevant pages of the document go with this question only (not into history).
        screen_now = await self._study_screen_look(utterance)
        study_ctx = self._study.context_for(utterance)
        if study_ctx and screen_now:
            study_ctx += "\n\nWhat is on the user's screen right now (OCR):\n" + screen_now
        if study_ctx:
            at = len(typed_messages) - 1 if typed_messages and typed_messages[-1].role == "user" else len(typed_messages)
            typed_messages.insert(at, LLMMessage(role="system", content=study_ctx))

        # ── Step 9: Execute plan ────────────────────────────────────────────
        # NOTE: This step includes the actual LLM call when the decision is LLM-type.
        # The LLMRouter will log provider, model, and duration separately at INFO level.
        _t0 = time.monotonic()
        results = await self._router.execute(
            plan=plan,
            session_id=sid,
            llm_messages=typed_messages,
            user_name=self._user_name,
        )
        _t_execute = (time.monotonic() - _t0) * 1000

        # ── Step 10: Compose response ───────────────────────────────────────
        #
        # V2: ResponseComposer handles multi-step aggregation + natural phrasing.
        _t0 = time.monotonic()
        primary_action = plan.first.action if plan.first else ""
        response_text = self._response_composer.compose(results, action=primary_action)
        _t_compose = (time.monotonic() - _t0) * 1000

        # ── Latency breakdown log ───────────────────────────────────────────
        _total_ms = (time.monotonic() - _pipeline_start) * 1000
        log.info(
            "[Brain latency] "
            "context_resolve={ctx:.0f}ms "
            "intent_classify={intent:.0f}ms "
            "decision={dec:.0f}ms "
            "memory_recall={mem:.0f}ms "
            "plan={plan:.0f}ms "
            "tool_execute={exe:.0f}ms "
            "compose={comp:.0f}ms "
            "total={tot:.0f}ms",
            ctx=_t_context,
            intent=_t_intent,
            dec=_t_decision,
            mem=_t_memory,
            plan=_t_plan,
            exe=_t_execute,
            comp=_t_compose,
            tot=_total_ms,
        )

        # ── Step 11: Record action in conversation ──────────────────────────
        if results:
            best = next((r for r in results if r.success), results[0])
            self._conversation.record_action(best.action, best.message)

        # ── Step 12: Add assistant turn ─────────────────────────────────────
        if response_text:
            self._conversation.add_turn(TurnRole.ASSISTANT, response_text)

        # ── Step 13: Store interaction in memory ────────────────────────────
        if self._memory is not None and response_text:
            try:
                await self._memory.store_interaction(
                    utterance=utterance,
                    response=response_text,
                    session_id=sid,
                    intent=intent.category.value if hasattr(intent, "category") and hasattr(intent.category, "value") else str(getattr(intent, "category", "")),
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("Brain: memory store failed (non-fatal): {exc}", exc=exc)

        # ── Step 14: Publish response event ─────────────────────────────────
        await self._bus.publish(BrainResponseReadyEvent(
            session_id=sid,
            response_text=response_text,
            decision_mode=decision.mode.value,
        ))

        log.info(
            "Response ready [{mode}]: '{resp}'",
            mode=decision.mode.value,
            resp=response_text[:80],
        )

        return response_text

    async def _dismiss_after_reply(self, delay_seconds: float = 3.5) -> None:
        """After the spoken reply: hide the window and end the conversation; the wake word stays on."""
        from spidy.ui.events import UIClosedEvent, UIHideEvent
        await asyncio.sleep(delay_seconds)
        await self._bus.publish(UIHideEvent(source="voice_dismiss"))
        await self._bus.publish(UIClosedEvent())

    async def _quit_after_farewell(self, delay_seconds: float = 3.5) -> None:
        """Give the spoken goodbye time to play, then ask the app to shut down."""
        from spidy.core.event_bus import SpidyQuitRequestedEvent
        await asyncio.sleep(delay_seconds)
        await self._bus.publish(SpidyQuitRequestedEvent())

    # ── EventBus handler ──────────────────────────────────────────────────

    async def _on_user_spoke(self, event: Any) -> None:
        """Handle voice.user_spoke events from the VoiceEngine."""
        utterance: str = getattr(event, "text", "") or getattr(event, "utterance", "")
        if utterance:
            await self.process(utterance)

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def session_id(self) -> str:
        return self._conversation.session_id

    @property
    def turn_count(self) -> int:
        return self._conversation.turn_count

    @property
    def memory(self) -> "MemoryInterface | None":
        """The connected memory interface (None until M6)."""
        return self._memory

    @property
    def knowledge(self) -> "KnowledgeInterface | None":
        """The connected knowledge interface (None until M8+)."""
        return self._knowledge

    @property
    def learning(self) -> "LearningInterface | None":
        """The connected learning interface (None until M9+)."""
        return self._learning

    @property
    def vision(self) -> "VisionInterface | None":
        """The connected vision interface (None until M9)."""
        return self._vision

    # ── M13: Autonomous Agent ──────────────────────────────────────────────

    def attach_agent(self, agent: "AutonomousAgent") -> None:
        """
        Attach an AutonomousAgent to this Brain instance.

        Called by SpidyCore (or tests) after both Brain and AutonomousAgent
        are constructed. This avoids circular imports at construction time.

        Parameters
        ----------
        agent:
            A fully-constructed AutonomousAgent that uses this Brain.
        """
        self._agent = agent
        log.debug("Brain: AutonomousAgent attached.")

    def _quick_actions(self):
        if getattr(self, "_quick", None) is None:
            from spidy.brain.quick_actions import QuickActions
            self._quick = QuickActions(announce=self._announce, memory=self._memory)
        return self._quick

    async def _write_code_file(self, language: str, description: str) -> str | None:
        """Write code live in VS Code: one file, or a whole planned project (frontend + backend ...)."""
        if self._llm is None:
            return None
        import re as _re
        from spidy.brain.project_builder import ProjectBuilder
        from spidy.brain.quick_actions import CODE_LANGUAGES, user_folder
        ext = next((e for lang, e in CODE_LANGUAGES.values() if lang == language), ".txt")
        words = _re.findall(r"[a-z0-9]+", description.lower())
        skip = {"a", "an", "the", "that", "which", "to", "of", "and", "create", "make", "write", "build", "generate",
                "code", "me", "using", "with", "in", "for", "please", "can", "you", "it", "open", "vs", "file",
                "program", "simple", "new", "some", "html", "python", "javascript", "language", "just", "any", "kind",
                "i", "want", "need", "on", "my", "vscode", "visual", "studio", "could", "would", "like", "spidy",
                "hey", "bro", "now", "then", "also", "show", "give", "live", "screen", "watch"}
        skip |= {w for k in CODE_LANGUAGES for w in k.split()}           # "java", "react", "go", ...
        stem = "_".join(w for w in words if w not in skip)[:40].strip("_") or ("website" if language == "html" else "program")
        root = user_folder("documents") / "Spidy Code"
        root.mkdir(parents=True, exist_ok=True)

        async def status(text: str) -> None:
            if text:
                from spidy.ui.events import UINotifyEvent
                await self._bus.publish(UINotifyEvent(title="", body=text, level="info"))

        builder = ProjectBuilder(self._llm, root, say=self._announce, status=status)
        try:
            return await builder.build(description, language=language, ext=ext, stem=stem)
        except Exception as exc:  # noqa: BLE001
            log.warning("Brain: live code writing failed: {e}", e=exc)
            return "Sorry, something went wrong while I was writing the code. Please try again."
    async def _announce(self, text: str) -> None:
        """Say something on Spidy's own initiative (a timer going off)."""
        from spidy.brain.events import BrainResponseReadyEvent
        from spidy.desktop.phone_actions import in_background_work
        await self._bus.publish(BrainResponseReadyEvent(
            session_id="background:updates" if in_background_work() else self._conversation.session_id,
            response_text=text, decision_mode="reminder",
        ))

    async def run_goal(self, goal: str, session_id: str | None = None) -> str:
        """
        Execute a high-level goal autonomously (Milestone 13).

        Delegates to the attached AutonomousAgent. If no agent is attached,
        falls back to Brain.process() for simple single-step goals.

        Parameters
        ----------
        goal:
            The user's high-level goal description
            (e.g. "Create a Flask project").
        session_id:
            Optional override for the session ID.

        Returns
        -------
        str
            Natural language response describing what was accomplished.
        """
        from spidy.permissions.local_policy import termination_requested
        if termination_requested(goal):
            return await self.process(goal, session_id=session_id)
        if self._phone_actions is not None:
            phone_reply = await self._phone_actions.handle(goal, session_id or self._conversation.session_id)
            if phone_reply is not None:
                sid = session_id or self._conversation.session_id
                self._conversation.add_turn(TurnRole.USER, goal)
                self._conversation.add_turn(TurnRole.ASSISTANT, phone_reply)
                await self._bus.publish(BrainResponseReadyEvent(session_id=sid, response_text=phone_reply, decision_mode="phone_action"))
                return phone_reply
        from spidy.brain.coding_tasks import is_repair_request, decode_request
        if termination_requested(goal) or is_repair_request(goal) or decode_request(goal) is not None:
            return await self.process(goal, session_id=session_id)
        quick = await self._quick_actions().try_handle(goal)
        if quick is not None and quick.reply:
            sid = session_id or self._conversation.session_id
            self._conversation.add_turn(TurnRole.USER, goal)
            self._conversation.add_turn(TurnRole.ASSISTANT, quick.reply)
            await self._bus.publish(BrainResponseReadyEvent(
                session_id=sid, response_text=quick.reply, decision_mode="quick_action",
            ))
            return quick.reply
        if quick is not None and (quick.rewrite or quick.code):
            return await self.process(goal, session_id=session_id)

        if self._agent is not None:
            sid = session_id or self._conversation.session_id
            response_text = await self._agent.run_goal(goal, session_id=sid)
            self._conversation.add_turn(TurnRole.USER, goal)
            self._conversation.add_turn(TurnRole.ASSISTANT, response_text)
            await self._bus.publish(BrainResponseReadyEvent(
                session_id=sid,
                response_text=response_text,
                decision_mode="goal",
            ))
            log.info(
                "Response ready [goal]: '{resp}'",
                resp=response_text[:80],
            )
            return response_text

        # Graceful fallback when no agent is attached:
        # treat the goal as a single Brain.process() call
        log.debug(
            "Brain.run_goal: no AutonomousAgent attached — falling back to process()"
        )
        return await self.process(goal, session_id=session_id)

    async def cancel_goal(self) -> bool:
        """
        Cancel the currently running autonomous goal.

        Returns
        -------
        bool
            True if a goal was cancelled, False if none was running.
        """
        background_cancelled = await self._phone_actions.cancel_work() if self._phone_actions is not None else False
        if self._agent is not None:
            return await self._agent.cancel_current_goal() or background_cancelled
        return background_cancelled

    def has_waiting_goal(self) -> bool:
        """True if an autonomous goal is waiting for user input."""
        return self._agent is not None and self._agent.has_waiting_goal()

    async def resume_goal(self, user_input: str) -> str:
        """Resume an active autonomous goal waiting for clarification."""
        if self._agent is not None:
            sid = self._conversation.session_id
            response_text = await self._agent.resume_with_user_input(user_input)
            self._conversation.add_turn(TurnRole.USER, user_input)
            self._conversation.add_turn(TurnRole.ASSISTANT, response_text)
            await self._bus.publish(BrainResponseReadyEvent(
                session_id=sid,
                response_text=response_text,
                decision_mode="goal_resume",
            ))
            return response_text
        return "No autonomous agent attached."

    @property
    def autonomous_agent(self) -> "AutonomousAgent | None":
        """The attached AutonomousAgent (None until attach_agent() is called)."""
        return self._agent

    # ── Private helpers ────────────────────────────────────────────────────

    @staticmethod
    def _compose_response(results: list) -> str:
        """
        Legacy single-result composer (kept for backward compatibility).

        V2 uses ResponseComposer.compose() directly in process().
        This method is retained so existing tests that call it still pass.
        """
        for result in results:
            if result.message:
                return result.message
        return ""
