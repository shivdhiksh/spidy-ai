"""
SpidyCore — Application Bootstrap & Orchestrator
=================================================
The root object that owns all modules and drives the application lifecycle.

Responsibilities
----------------
1. Parse & validate configuration (ConfigManager)
2. Configure the logging system
3. Instantiate the event bus
4. Instantiate and initialise each module in dependency order
5. Start the main run loop (voice-driven or text-input REPL)
6. Handle graceful shutdown (SIGINT, SIGTERM, Windows CTRL+C)

Architecture
------------
SpidyCore is NOT a singleton. In tests, you can create multiple instances
with different configs. In production, main.py creates exactly one and runs it.

Module Dependency Order (bottom-up)
------------------------------------
 1. Logger           (no deps)
 2. ConfigManager    (no deps)
 3. EventBus         (no deps)
 4. DeviceManager    (CUDA detection)
 5. MemoryManager    (EventBus, config)       Milestone 8
 6. VisionManager    (EventBus, config)       Milestone 9
 7. KnowledgeManager (EventBus, config)       Milestone 10
 8. VoiceEngine      (wake word, STT, TTS)    Milestone 1
 9. ObserverManager  (desktop context)        Milestone 2
10. Brain            (all of the above)       Milestone 3
11. SpidyApp / Qt    (EventBus, asyncio loop) Milestone 5

Run modes
---------
production (default):
    Brain listens for ``voice.user_spoke`` events from VoiceEngine.
    Qt overlay is shown if ``ui.enabled`` is True.

text mode (--text-mode):
    An asyncio stdin REPL loop sends input directly to ``Brain.process()``.
    Voice pipeline is not started. Useful for testing without audio hardware.

Example
-------
    import asyncio
    from spidy.core.app import SpidyCore

    async def main():
        core = SpidyCore()
        await core.start()

    asyncio.run(main())
"""

from __future__ import annotations

import asyncio
import signal
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from spidy.config.manager import ConfigManager, SpidyConfig
from spidy.core.device import DeviceManager
from spidy.core.event_bus import EventBus, SpidyStartedEvent, SpidyShuttingDownEvent
from spidy.core.lifecycle import AppLifecycleState, LifecycleState
from spidy.logging import configure as configure_logging
from spidy.logging.logger import get_logger

if TYPE_CHECKING:
    from spidy.core.single_instance import SingleInstanceGuard
    from spidy.brain.brain import Brain
    from spidy.memory.manager import MemoryManager
    from spidy.vision.manager import VisionManager
    from spidy.knowledge.manager import KnowledgeManager
    from spidy.learning.manager import LearningManager
    from spidy.perception.voice.engine import VoiceEngine
    from spidy.perception.context.observer_manager import ObserverManager
    from spidy.plugins.manager import PluginManager
    from spidy.ui.app import SpidyApp
    from spidy.ui.brain_bridge import BrainUIBridge
    from spidy.voice.continuous import ContinuousVoiceController

log = get_logger(__name__)


# Actions the autonomous agent cannot plan ("No tasks were executed") but the chat pipeline's
# skills answer directly.
_CHAT_PIPELINE_ACTIONS = frozenset({"get_system_info"})


class SpidyCore:
    """
    Root application object. Owns all module instances.

    Parameters
    ----------
    config_path:
        Path to the YAML config file. Defaults to ``config/spidy_config.yaml``
        relative to the current working directory.
    text_mode:
        When True, skip the voice pipeline and open an interactive text REPL
        that feeds input directly into the Brain. Useful for testing without
        audio hardware.
    """

    def __init__(
        self,
        config_path: Path | None = None,
        text_mode: bool = False,
        start_hidden: bool = False,
        single_instance: bool = True,
        bus: EventBus | None = None,
    ) -> None:
        self._state = LifecycleState.CREATED
        self._operational_state = AppLifecycleState.STARTING
        self._config_path = config_path
        self._text_mode = text_mode
        self._start_hidden = start_hidden
        self._single_instance = single_instance
        self._single_instance_guard: "SingleInstanceGuard | None" = None
        self._config_mgr: ConfigManager | None = None
        self._settings: SpidyConfig | None = None
        self._bus: EventBus | None = bus
        self._device_mgr: DeviceManager | None = None
        self._voice_engine: VoiceEngine | None = None
        self._voice_controller: "ContinuousVoiceController | None" = None
        self._observer_mgr: ObserverManager | None = None
        self._brain: Brain | None = None
        self._cloud_bridge = None
        self._memory_mgr: MemoryManager | None = None
        self._vision_mgr: VisionManager | None = None
        self._knowledge_mgr: KnowledgeManager | None = None
        self._learning_mgr: LearningManager | None = None
        self._plugin_mgr: "PluginManager | None" = None
        self._ui_app: SpidyApp | None = None
        self._ui_thread: threading.Thread | None = None
        self._brain_ui_bridge: "BrainUIBridge | None" = None
        self._shutdown_event = asyncio.Event()

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def state(self) -> LifecycleState:
        return self._state

    @property
    def operational_state(self) -> AppLifecycleState:
        """Detailed operational lifecycle state."""
        return self._operational_state

    @property
    def ui_app(self) -> "SpidyApp | None":
        """The active SpidyApp Qt UI instance, if UI is running."""
        return self._ui_app

    @property
    def settings(self) -> SpidyConfig:
        if self._settings is None:
            raise RuntimeError("SpidyCore not initialised. Call start() first.")
        return self._settings

    @property
    def bus(self) -> EventBus:
        if self._bus is None:
            raise RuntimeError("SpidyCore not initialised. Call start() first.")
        return self._bus

    @property
    def brain(self) -> "Brain | None":
        """The active Brain instance (None until _run() completes startup)."""
        return self._brain

    @property
    def memory(self) -> "MemoryManager | None":
        """The active MemoryManager (None if disabled or failed to start)."""
        return self._memory_mgr

    @property
    def vision(self) -> "VisionManager | None":
        """The active VisionManager (None if disabled or failed to start)."""
        return self._vision_mgr

    @property
    def knowledge(self) -> "KnowledgeManager | None":
        """The active KnowledgeManager (None if disabled or failed to start)."""
        return self._knowledge_mgr

    @property
    def learning(self) -> "LearningManager | None":
        """The active LearningManager (None if disabled or failed to start)."""
        return self._learning_mgr

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def start(self) -> None:
        """
        Full application start sequence.

        Drives the state machine from CREATED → RUNNING.
        Blocks until shutdown is requested.
        Safe and idempotent: returns safely if already active or running.
        """
        if self._state in (LifecycleState.INITIALISING, LifecycleState.READY, LifecycleState.RUNNING):
            log.warning("[SPIDY LIFECYCLE] start() called on already active SpidyCore instance; ignoring duplicate start.")
            return

        if self._single_instance:
            from spidy.core.single_instance import SingleInstanceGuard
            self._single_instance_guard = SingleInstanceGuard()
            if not self._single_instance_guard.acquire():
                # A background start (login/unlock task) only needs Spidy to be running: ping quietly
                # instead of popping the window up on every unlock. A manual start shows the HUD.
                ping = "PING" if self._start_hidden else "RESTORE_HUD"
                if self._single_instance_guard.notify_existing_instance(ping):
                    log.info("[SPIDY LIFECYCLE] Another Spidy instance is already running ({p}); exiting.", p=ping)
                    self._state = LifecycleState.STOPPED
                    self._operational_state = AppLifecycleState.STOPPED
                    return
                # The lock exists but nobody answers: a previous Spidy hung while exiting and
                # Windows is still holding its lock. Quitting here would make Spidy silently
                # fail to start (also at login), so start anyway.
                log.warning(
                    "[SPIDY LIFECYCLE] Single-instance lock is held but the owner does not respond "
                    "(stale lock from a hung exit); starting anyway."
                )

        try:
            await self._initialise()
            await self._run()
        except Exception as exc:
            self._transition(LifecycleState.ERROR)
            self._operational_state = AppLifecycleState.STOPPED
            log.critical("Fatal error during startup: {exc}", exc=exc)
            raise
        finally:
            await self._stop()

    async def request_shutdown(self) -> None:
        """
        Request graceful shutdown from anywhere in the application.

        This is the only correct way to stop Spidy. It publishes the
        shutdown event so all modules can clean up.
        """
        log.info("Shutdown requested.")
        from spidy.core.watchdog import arm_shutdown_watchdog
        arm_shutdown_watchdog(15.0)   # if graceful shutdown stalls, still exit (and dump stacks)
        await self._halt_activity()
        if self._bus:
            await self._bus.publish(SpidyShuttingDownEvent())
        self._shutdown_event.set()

    async def _halt_activity(self) -> None:
        """Stop speaking and abandon the running goal, so closing Spidy ends everything at once."""
        if self._voice_controller is not None:
            self._voice_controller.halt()
        if self._brain is not None:
            try:
                await asyncio.wait_for(self._brain.cancel_goal(), timeout=3.0)
            except Exception as exc:  # noqa: BLE001
                log.debug("Cancelling the running goal on shutdown failed: {exc}", exc=exc)

    async def _on_ui_closed(self, event: Any) -> None:
        """The window's X: stop talking and drop running tasks, but stay alive listening for the wake word."""
        background = getattr(self._brain, '_phone_actions', None)
        if background is not None and background.has_work():
            log.info('[SPIDY LIFECYCLE] window closed -- background work continues; stopping desktop speech.')
            if self._voice_controller is not None:
                self._voice_controller.halt()
        else:
            await self._halt_activity()
        vc = self._voice_controller
        if vc is not None:
            try:
                await vc._session.deactivate(reason="window_closed")
                vc._engine.return_to_sleeping()
            except Exception as exc:  # noqa: BLE001
                log.debug("Ending the voice session on close failed: {exc}", exc=exc)

    async def _on_ui_command(self, event: Any) -> None:
        """A command typed or clicked in the UI: route it exactly like a spoken one."""
        text = (getattr(event, "text", "") or "").strip()
        if not text or self._brain is None:
            return
        from spidy.brain.goal_intent_classifier import GoalIntentClassifier
        from spidy.brain.intent_classifier import IntentClassifier
        try:
            intent = await IntentClassifier().classify(text)
            if intent.action == "cancel_goal":
                await self._brain.cancel_goal()
            elif intent.action in _CHAT_PIPELINE_ACTIONS:
                await self._brain.process(text)
            elif GoalIntentClassifier().is_executable(intent):
                await self._brain.run_goal(text)
            else:
                await self._brain.process(text)
        except Exception as exc:  # noqa: BLE001
            log.error("UI command failed: {exc}", exc=exc)

    async def _on_quit_requested(self, event: Any) -> None:
        """Handle the user's spoken/typed request to close Spidy."""
        log.info("[SPIDY LIFECYCLE] quit requested by user.")
        await self.request_shutdown()

    async def stop(self) -> None:
        """Gracefully stop Spidy and all running services."""
        await self._stop()

    # ── Private implementation ────────────────────────────────────────────

    def _transition(self, new_state: LifecycleState) -> None:
        """Validate and apply a state transition."""
        if not self._state.can_transition_to(new_state):
            raise RuntimeError(
                f"Invalid lifecycle transition: {self._state} → {new_state}"
            )
        log.debug(
            "Lifecycle: {old} → {new}",
            old=self._state.name,
            new=new_state.name,
        )
        self._state = new_state

    async def _initialise(self) -> None:
        """Step 1: Bootstrap all foundation services."""
        self._transition(LifecycleState.INITIALISING)
        log.info("=" * 60)
        log.info("  Spidy is starting up...")
        if self._text_mode:
            log.info("  Mode: TEXT REPL (voice pipeline disabled)")
        log.info("=" * 60)

        # ── 1. Configuration ──────────────────────────────────────────────
        self._config_mgr = ConfigManager(config_path=self._config_path)
        self._settings = self._config_mgr.load()

        # ── 1a. LLM provider chain startup log (no Ollama health check) ──────
        await self._log_llm_provider_chain()


        # ── 2. Logging (reconfigure with values from config) ──────────────
        log_dir = self._settings.paths.resolve("log_dir")
        configure_logging(
            level=self._settings.logging.level,
            log_dir=log_dir,
            rotation=self._settings.logging.rotation,
            retention=self._settings.logging.retention,
            colorize=self._settings.logging.colorize,
            backtrace=self._settings.logging.backtrace,
            diagnose=self._settings.logging.diagnose and self._settings.app.debug,
        )

        # ── 3. Event Bus ──────────────────────────────────────────────────
        self._bus = EventBus()
        loop = asyncio.get_running_loop()
        self._bus.set_loop(loop)
        # "Close yourself" / "quit Spidy" (see brain.self_commands) really exits the process.
        self._bus.subscribe("system.quit_requested", self._on_quit_requested)
        self._bus.subscribe("ui.closed", self._on_ui_closed)
        self._bus.subscribe("ui.command_submitted", self._on_ui_command)

        # ── 1b. Qt UI + desktop pet right away (they only need config + bus), so the pet is on the
        # desktop seconds after login instead of after memory / knowledge / voice have loaded.
        self._ui_started_early = False
        if self._settings and self._settings.ui.enabled and not self._text_mode and self._bus is not None:
            try:
                is_bg = self._start_hidden or getattr(getattr(self._settings, "app", None), "start_hidden", False)
                self._start_ui_thread(asyncio.get_running_loop(), start_hidden=is_bg)
                self._ui_started_early = True
            except Exception as exc:  # noqa: BLE001 -- fall back to the normal (late) start
                log.warning("Early UI start failed: {exc}", exc=exc)

        # ── 4. Device Manager (CUDA detection) ───────────────────────────
        self._device_mgr = DeviceManager()
        self._device_mgr.detect()
        self._log_ai_runtime_summary()

        # ── 5. OS Signal Handlers (CTRL+C, SIGTERM) ───────────────────────
        self._register_signal_handlers()

        self._transition(LifecycleState.READY)
        log.info(
            "Spidy v{v} ready | Hello, {name}!",
            v=self._settings.app.version,
            name=self._settings.app.user_name,
        )

        # ── 6. Memory Engine (Milestone 8) ────────────────────────────────
        if self._settings.memory.enabled:
            try:
                from spidy.memory.manager import MemoryManager
                memory_dir = self._settings.paths.resolve("memory_dir")
                memory_dir.mkdir(parents=True, exist_ok=True)
                self._memory_mgr = MemoryManager(
                    config=self._settings.memory,
                    bus=self._bus,
                    memory_dir=memory_dir,
                )
                await self._memory_mgr.initialize()
                log.info("MemoryManager initialised.")
            except Exception as exc:
                log.warning(
                    "MemoryManager failed to initialise (non-fatal): {exc}. "
                    "Running without memory.",
                    exc=exc,
                )
                self._memory_mgr = None

        # ── 7. Vision Engine (Milestone 9) ───────────────────────────────
        if self._settings.vision.enabled:
            try:
                from spidy.vision.manager import VisionManager
                self._vision_mgr = VisionManager(
                    config=self._settings.vision,
                    bus=self._bus,
                )
                await self._vision_mgr.initialize()
                log.info("VisionManager initialised.")
            except Exception as exc:
                log.warning(
                    "VisionManager failed to initialise (non-fatal): {exc}. "
                    "Running without vision.",
                    exc=exc,
                )
                self._vision_mgr = None

        # ── 8. Knowledge Engine (Milestone 10) ───────────────────────
        if getattr(self._settings.knowledge, "enabled", True):
            try:
                from spidy.knowledge.manager import KnowledgeManager
                knowledge_dir = self._settings.paths.resolve("data_dir") / "knowledge"
                knowledge_dir.mkdir(parents=True, exist_ok=True)
                self._knowledge_mgr = KnowledgeManager(
                    config=self._settings.knowledge,
                    bus=self._bus,
                    knowledge_dir=knowledge_dir,
                )
                await self._knowledge_mgr.initialize()
                log.info("KnowledgeManager initialised.")
            except Exception as exc:
                log.warning(
                    "KnowledgeManager failed to initialise (non-fatal): {exc}. "
                    "Running without knowledge engine.",
                    exc=exc,
                )
                self._knowledge_mgr = None

        # ── 9. Learning Engine (Milestone 11) ────────────────────────
        if getattr(self._settings.learning, "enabled", True):
            try:
                from spidy.learning.manager import LearningManager
                memory_dir = self._settings.paths.resolve("memory_dir")
                memory_dir.mkdir(parents=True, exist_ok=True)
                self._learning_mgr = LearningManager(
                    config=self._settings.learning,
                    bus=self._bus,
                    learning_dir=memory_dir,
                )
                await self._learning_mgr.initialize()
                log.info("LearningManager initialised.")
            except Exception as exc:
                log.warning(
                    "LearningManager failed to initialise (non-fatal): {exc}. "
                    "Running without learning engine.",
                    exc=exc,
                )
                self._learning_mgr = None

    def _log_ai_runtime_summary(self) -> None:
        """Log structured AI runtime and device placement status."""
        if self._settings is None:
            return

        # STT
        stt_cfg = self._settings.voice.stt
        log.info(
            "[STT] model={model} | device={device} | compute_type={ct}",
            model=stt_cfg.model,
            device=stt_cfg.device,
            ct=stt_cfg.compute_type,
        )
        # STT Barge-in
        bi_cfg = self._settings.voice.barge_in
        log.info(
            "[STT BARGE-IN] model={model} | device={device} | compute_type={ct}",
            model=bi_cfg.model,
            device=getattr(bi_cfg, "device", "cpu"),
            ct=getattr(bi_cfg, "compute_type", "int8"),
        )
        # Embedding
        emb_model = getattr(self._settings.memory.semantic, "embedding_model", "all-MiniLM-L6-v2")
        emb_dev = getattr(self._settings.memory.semantic, "device", "cpu")
        log.info(
            "[EMBEDDING] model={model} | device={device} | shared_instance=true",
            model=emb_model,
            device=emb_dev,
        )
        # LLM provider chain
        providers = getattr(self._settings.llm, "providers", [])
        provider_names = [p.name for p in providers if p.enabled]
        log.info(
            "[LLM] provider_chain={chain}",
            chain=" -> ".join(provider_names) if provider_names else "(none configured)",
        )

    async def _log_llm_provider_chain(self) -> None:
        """
        Log the active LLM provider chain at startup.

        Replaces the old Ollama-specific health check. Does NOT connect to
        any local endpoint (no localhost:11434 call). Only logs provider names
        and model slugs — API key values are never logged.
        """
        assert self._settings is not None
        providers = getattr(self._settings.llm, "providers", [])
        enabled = [p for p in providers if p.enabled]

        if not enabled:
            log.warning(
                "[LLM] No providers enabled. Set NVIDIA_API_KEY or "
                "OPENROUTER_API_KEY to enable cloud LLM inference."
            )
            return

        log.info("[LLM] Provider chain configured ({n} provider(s)):", n=len(enabled))
        for idx, p in enumerate(enabled):
            role = "primary" if idx == 0 else "fallback"
            log.info(
                "  [{idx}] {name} | model={model} | role={role}",
                idx=idx + 1,
                name=p.name,
                model=p.model or "(default)",
                role=role,
            )

    async def _run(self) -> None:
        """Step 2: Start all services and enter the main event loop."""
        self._transition(LifecycleState.RUNNING)
        loop = asyncio.get_running_loop()

        # ── Start VoiceEngine (skipped in text mode) ──────────────────────
        # [DIAG-1] Log whether wake-word is enabled before attempting to start.
        _wake_enabled = (
            not self._text_mode
            and self._settings is not None
            and self._settings.voice.wake_word.enabled
        )
        log.info(
            "[VOICE DIAG-1] wake_word.enabled={v} | text_mode={t}",
            v=getattr(getattr(getattr(self._settings, 'voice', None), 'wake_word', None), 'enabled', None)
              if self._settings else None,
            t=self._text_mode,
        )
        if _wake_enabled:
            # [DIAG-2] Entering VoiceEngine startup block.
            log.info("[VOICE DIAG-2] Entering VoiceEngine startup block.")
            try:
                from spidy.perception.voice.factory import VoiceEngineFactory
                self._voice_engine = VoiceEngineFactory.build(
                    self._settings, self._bus
                )
                # [DIAG-3] VoiceEngine object created successfully.
                log.info(
                    "[VOICE DIAG-3] VoiceEngine created: {cls}",
                    cls=type(self._voice_engine).__name__,
                )
                await self._voice_engine.start()
                # [DIAG-4] VoiceEngine.start() awaited successfully.
                log.info(
                    "[VOICE DIAG-4] VoiceEngine.start() completed. "
                    "State={s}",
                    s=self._voice_engine.state.name,
                )
                log.info("VoiceEngine running. Say the wake word to activate Spidy.")
            except Exception as exc:
                log.exception(
                    "[VOICE DIAG] VoiceEngine failed to start — full traceback below. "
                    "exc={exc}. Running without voice.",
                    exc=exc,
                )
                self._voice_engine = None

        # ── Start ObserverManager (if context monitoring enabled) ─────────
        if self._settings and self._settings.context.enabled:
            try:
                from spidy.perception.context.observer_manager import ObserverManager
                self._observer_mgr = ObserverManager(
                    bus=self._bus,
                    config=self._settings.context,
                )
                await self._observer_mgr.start()
                log.info("ObserverManager running. Desktop context is active.")
            except Exception as exc:
                log.warning(
                    "ObserverManager failed to start (non-fatal): {exc}. "
                    "Running without context observation.",
                    exc=exc,
                )
                self._observer_mgr = None

        # ── Start Brain (always on, if reasoning config present) ──────────
        if self._settings:
            try:
                from spidy.brain.brain import Brain
                from spidy.llm.client import LLMClientFactory
                from spidy.skills.registry import SkillRegistry
                from spidy.skills.builtin import register_builtin_skills
                from spidy.skills.desktop import register_desktop_skills

                skill_registry = SkillRegistry()
                if self._settings.llm and getattr(self._settings.llm, "providers", None):
                    llm_client = LLMClientFactory.build_router(self._settings.llm, bus=self._bus)
                else:
                    llm_client = LLMClientFactory.build(self._settings.reasoning)

                # Register built-in skills
                register_builtin_skills(
                    skill_registry,
                    config=self._settings.skills,
                    bus=self._bus,
                    notes_file=getattr(self._settings.skills, "notes_file", "notes.jsonl"),
                )

                # Register desktop & file agent skills (Milestone 6)
                register_desktop_skills(
                    skill_registry,
                    config=self._settings.skills,
                    bus=self._bus,
                )

                # Register browser agent skills (Milestone 7)
                from spidy.skills.browser import register_browser_skills
                register_browser_skills(
                    skill_registry,
                    config=self._settings.skills,
                    bus=self._bus,
                )

                self._brain = Brain(
                    bus=self._bus,
                    config=self._settings.reasoning,
                    skill_registry=skill_registry,
                    llm_client=llm_client,
                    memory=self._memory_mgr,
                    vision=self._vision_mgr,
                    knowledge=self._knowledge_mgr,
                    learning=self._learning_mgr,
                    user_name=self._settings.app.user_name,
                )
                await self._brain.start()
                from spidy.desktop.cloud_bridge import CloudLaptopBridge
                self._cloud_bridge = CloudLaptopBridge.configured(self._answer_phone_text)
                if self._cloud_bridge is not None:
                    self._cloud_bridge.start()
                from spidy.desktop.phone_actions import PhoneActions
                self._brain._phone_actions = PhoneActions(
                    self._request_phone_call, self._brain.run_goal, self._announce_background,
                )
                await self._brain._phone_actions.start()
                log.info("Brain running. Ready to process utterances.")

                # ── Start Brain↔UI bridge ─────────────────────────────────
                # Translates brain.* events → ui.* events so the overlay
                # chat view receives conversation turns. Active in all modes.
                from spidy.ui.brain_bridge import BrainUIBridge
                self._brain_ui_bridge = BrainUIBridge(bus=self._bus)
                self._brain_ui_bridge.start()
                log.info("BrainUIBridge started. Overlay will now display chat.")

                # ── Attach AutonomousAgent (Milestone 13) ─────────────────
                # Build the agent and wire it to the Brain AFTER the Brain has
                # started so all skill routes are registered first.
                try:
                    from spidy.agent.agent import AutonomousAgent
                    autonomous_agent = AutonomousAgent(
                        brain=self._brain,
                        bus=self._bus,
                        llm_client=llm_client,
                    )
                    self._brain.attach_agent(autonomous_agent)
                    log.info("AutonomousAgent attached to Brain.")
                except Exception as exc:
                    log.warning(
                        "AutonomousAgent failed to attach (non-fatal): {exc}. "
                        "Brain will still handle single-step commands.",
                        exc=exc,
                    )

                # ── Milestone 14: ContinuousVoiceController ───────────────
                if self._voice_engine is not None and self._settings:
                    # [DIAG-7] Entering ContinuousVoiceController construction block.
                    log.info(
                        "[VOICE DIAG-7] Building ContinuousVoiceController "
                        "(voice_engine={ve}).",
                        ve=type(self._voice_engine).__name__,
                    )
                    try:
                        from spidy.perception.voice.factory import VoiceEngineFactory
                        self._voice_controller = VoiceEngineFactory.build_controller(
                            voice_engine=self._voice_engine,
                            brain=self._brain,
                            bus=self._bus,
                            config=self._settings,
                        )
                        # [DIAG-7b] Controller object created.
                        log.info(
                            "[VOICE DIAG-7b] ContinuousVoiceController constructed: {cls}",
                            cls=type(self._voice_controller).__name__,
                        )
                        await self._voice_controller.start()
                        # [DIAG-8] VoiceController.start() awaited successfully.
                        log.info(
                            "[VOICE DIAG-8] ContinuousVoiceController.start() completed. "
                            "is_running={r}",
                            r=self._voice_controller.is_running,
                        )
                        # [DIAG-9] Report whether the wake-word listener loop is active.
                        log.info(
                            "[VOICE DIAG-9] Wake-word listener loop active: {active} "
                            "(capture_engine running: {cap})",
                            active=self._voice_engine.state.name != "STOPPED",
                            cap=self._voice_engine._capture_engine.is_running,  # noqa: SLF001
                        )
                        log.info(
                            "ContinuousVoiceController started. "
                            "Voice companion is active."
                        )
                    except Exception as exc:
                        log.warning(
                            "ContinuousVoiceController failed to start (non-fatal): "
                            "{exc}. Running in basic voice mode.",
                            exc=exc,
                        )
                        self._voice_controller = None

                if self._settings.plugins.enabled:
                    try:
                        from spidy.plugins.manager import PluginManager
                        plugins_dir = Path(
                            getattr(self._settings.paths, "plugins_dir", "plugins")
                        ).resolve()
                        plugins_dir.mkdir(parents=True, exist_ok=True)
                        self._plugin_mgr = PluginManager(
                            config=self._settings.plugins,
                            bus=self._bus,
                            skill_registry=skill_registry,
                            plugins_dir=plugins_dir,
                        )
                        await self._plugin_mgr.initialize()
                        log.info("PluginManager running.")
                    except Exception as exc:
                        log.warning(
                            "PluginManager failed to start (non-fatal): {exc}. "
                            "Running without plugins.",
                            exc=exc,
                        )
                        self._plugin_mgr = None

            except Exception as exc:
                log.warning(
                    "Brain failed to start (non-fatal): {exc}. Running without Brain.",
                    exc=exc,
                )
                self._brain = None

        # ── Start single-instance IPC listener (if primary instance) ──────
        if self._single_instance_guard and self._single_instance_guard.is_primary:
            def _on_ipc_command(cmd: str) -> None:
                if cmd in ("RESTORE_HUD", "SHOW_HUD"):
                    from spidy.ui.events import UIShowEvent
                    if self._bus:
                        self._bus.publish_threadsafe(UIShowEvent(source="single_instance_launch"))
                elif cmd == "QUIT":   # py -m spidy.main --quit
                    from spidy.core.event_bus import SpidyQuitRequestedEvent
                    if self._bus:
                        self._bus.publish_threadsafe(SpidyQuitRequestedEvent())
            self._single_instance_guard.start_listener(_on_ipc_command)

        # ── Start Qt Overlay UI (Milestone 5) ─────────────────────────────
        is_bg = self._start_hidden or getattr(getattr(self._settings, "app", None), "start_hidden", False)
        if self._settings and self._settings.ui.enabled:
            if not getattr(self, "_ui_started_early", False):
                self._start_ui_thread(loop, start_hidden=is_bg)
            self._operational_state = AppLifecycleState.HUD_HIDDEN if is_bg else AppLifecycleState.HUD_VISIBLE
        else:
            self._operational_state = AppLifecycleState.RUNNING

        # Announce to all modules that we are live
        await self._bus.publish(SpidyStartedEvent())
        log.info(
            "[SPIDY LIFECYCLE] startup complete | background_mode={bg} | voice_active={va}",
            bg=is_bg,
            va=self._voice_engine is not None,
        )
        if self._voice_engine is not None:
            log.info("[WAKE] listener active")

        if self._text_mode:
            log.info(
                "Spidy is running in TEXT MODE. "
                "Type a command and press Enter. Type 'quit' or 'exit' to stop."
            )
            await self._run_text_repl()
        else:
            log.info("Spidy is running. Waiting for shutdown signal...")
            # Block until shutdown is requested
            await self._shutdown_event.wait()

    async def _run_text_repl(self) -> None:
        """
        Interactive text REPL for testing without voice hardware.

        M13.1: Classifies each utterance before processing:
          - Executable intents (launch_app, search_files, create_folder, etc.)
            → brain.run_goal()  (AutonomousAgent multi-step pipeline)
          - Cancel commands → brain.cancel_goal()
          - Conversational intents (greet, chat, calculate, help, etc.)
            → brain.process()  (single-step Brain pipeline, unchanged)

        Exits on 'quit', 'exit', or CTRL+C / CTRL+D.
        """
        from spidy.brain.intent_classifier import IntentClassifier
        from spidy.brain.goal_intent_classifier import GoalIntentClassifier

        _intent_clf = IntentClassifier()
        _goal_clf = GoalIntentClassifier()

        loop = asyncio.get_running_loop()
        print("\n" + "=" * 60)
        print("  Spidy Text REPL — type a command, press Enter")
        print("  Type 'quit' or 'exit' to stop.")
        print("=" * 60)

        while not self._shutdown_event.is_set():
            try:
                # run_in_executor keeps the asyncio loop alive while blocking on input
                line: str = await loop.run_in_executor(None, self._prompt_user)
            except EOFError:
                # CTRL+D
                break

            line = line.strip()
            if not line:
                continue

            if line.lower() in {"quit", "exit", "bye", "stop"}:
                break

            if self._brain is not None:
                try:
                    # ── M13.1: Classify utterance for routing ───────────────
                    intent = await _intent_clf.classify(line)

                    # Cancel goal — special case handled immediately
                    if intent.action == "cancel_goal":
                        cancelled = await self._brain.cancel_goal()
                        if cancelled:
                            print("\n  Spidy: Goal cancelled.\n")
                        else:
                            print("\n  Spidy: No goal is currently running.\n")
                        continue

                    # Route: goal vs chat
                    if _goal_clf.is_executable(intent):
                        log.debug(
                            "REPL: routing '{a}' → run_goal()",
                            a=intent.action,
                        )
                        response = await self._brain.run_goal(line)
                    else:
                        log.debug(
                            "REPL: routing '{a}' → process()",
                            a=intent.action,
                        )
                        response = await self._brain.process(line)

                    if response:
                        print(f"\n  Spidy: {response}\n")
                    else:
                        print("  [Spidy: (no response)]\n")
                except Exception as exc:
                    log.error("Text REPL: brain error: {exc}", exc=exc)
                    print(f"  [Error: {exc}]\n")
            else:
                print("  [Brain is not running — cannot process input]\n")

        await self.request_shutdown()

    @staticmethod
    def _prompt_user() -> str:
        """Blocking stdin read — called from thread executor."""
        try:
            return input("You: ")
        except EOFError:
            raise

    async def _answer_phone_text(self, text: str, sid: str) -> str:
        if self._brain is None:
            raise RuntimeError("Spidy is still starting. Try again in a moment.")
        from spidy.brain.goal_intent_classifier import GoalIntentClassifier
        from spidy.brain.intent_classifier import IntentClassifier
        import re

        text = re.sub(
            r"^(open|launch) (?:way score|vs score|we score|vee ess code)[.!]?$",
            r"\1 VS Code", text.strip(), flags=re.IGNORECASE,
        )
        if re.fullmatch(r"(?:please )?cancel(?: (?:that|the task|task|goal|the current goal|the current task))?[.!]?", text, re.IGNORECASE):
            stopped = await self._brain.cancel_goal()
            return "I stopped the current task." if stopped else "There isn't a task running right now."

        intent = await IntentClassifier().classify(text)
        if intent.action == "cancel_goal":
            stopped = await self._brain.cancel_goal()
            reply = "I stopped the current task." if stopped else "There isn't a task running right now."
        elif intent.action in _CHAT_PIPELINE_ACTIONS or intent.action == "launch_app":
            reply = await self._brain.process(text, session_id=sid)
        elif GoalIntentClassifier().is_executable(intent):
            reply = await self._brain.run_goal(text, session_id=sid)
        else:
            reply = await self._brain.process(text, session_id=sid)

        return (reply or "I don't have a response for that yet.").strip()

    async def _phone_pipeline(self):
        if not hasattr(self, "_phone_pipeline_lock"):
            self._phone_pipeline_lock = asyncio.Lock()
        async with self._phone_pipeline_lock:
            if getattr(self, "_phone_conversation", None) is None:
                from spidy.desktop.phone_voice import PhoneConversation
                from spidy.perception.voice.tts.piper import PiperTTSEngine
                cfg = self._settings.voice
                desktop_tts = getattr(self._voice_engine, "_tts", None)
                tts = desktop_tts if isinstance(desktop_tts, PiperTTSEngine) else getattr(desktop_tts, "_fallback", None)
                if not isinstance(tts, PiperTTSEngine) or not getattr(tts, "_loaded", False):
                    tts = PiperTTSEngine(voice=cfg.tts.voice, speed=cfg.tts.speed, volume=1.0)
                    await asyncio.to_thread(tts.load)
                recognizer = getattr(self._voice_engine, "_recognizer", None)
                if recognizer is None:
                    from spidy.perception.voice.stt.whisper import FasterWhisperRecognizer
                    recognizer = FasterWhisperRecognizer(model_size=cfg.stt.model, device=cfg.stt.device, compute_type=cfg.stt.compute_type, language=cfg.stt.language)
                    await asyncio.to_thread(recognizer.load)
                self._phone_conversation = PhoneConversation(self._answer_phone_text, recognizer, tts)
            return self._phone_conversation

    async def _process_phone_audio(self, pcm: bytes, call_id: str) -> dict:
        return await (await self._phone_pipeline()).voice(pcm, call_id)

    async def _process_phone_greeting(self, session: str, announcement: str = "") -> dict:
        return await (await self._phone_pipeline()).greeting(session, announcement)

    async def _request_phone_call(self, announcement: str) -> None:
        """Request a real ring on the Qt-owned bridge and await a ring or a concrete error."""
        if getattr(self, '_cloud_bridge', None) is not None:
            await self._cloud_bridge.notify(announcement)
            return
        bridge = getattr(self._ui_app, '_bridge', None)
        if bridge is None:
            raise RuntimeError('The phone bridge is not ready. Start the Spidy desktop dashboard.')
        await (await self._phone_pipeline()).prepare_greeting(announcement)
        loop = asyncio.get_running_loop()
        result = loop.create_future()

        def receive(ok, message):
            def resolve():
                if not result.done():
                    if ok:
                        result.set_result(None)
                    else:
                        result.set_exception(RuntimeError(message))
            loop.call_soon_threadsafe(resolve)

        bridge.phone_call_requested.emit(announcement, receive)
        await asyncio.wait_for(result, timeout=100)

    async def _announce_background(self, text: str) -> None:
        from spidy.brain.events import BrainResponseReadyEvent
        await self._bus.publish(BrainResponseReadyEvent(
            session_id='background:updates', response_text=text, decision_mode='background_update',
        ))

    async def _process_phone_message(self, text: str, session: str) -> dict:
        # Text messaging works even when audio hardware or models are unavailable.
        reply = await self._answer_phone_text(text, f"phone:{session}")
        return {"text": text, "reply": reply}

    def _start_ui_thread(self, loop: asyncio.AbstractEventLoop, start_hidden: bool = False) -> None:
        """
        Start the Qt overlay UI in a dedicated daemon thread.

        Qt requires its own event loop, which cannot share the asyncio loop.
        We pass the asyncio loop to SpidyApp so it can publish events back
        into asyncio thread-safely.
        """
        assert self._settings is not None
        assert self._bus is not None

        def _on_ui_quit() -> None:
            asyncio.run_coroutine_threadsafe(self.request_shutdown(), loop)

        def _phone_request(coroutine):
            future = asyncio.run_coroutine_threadsafe(coroutine, loop)
            try:
                return future.result(timeout=900)
            except TimeoutError:
                future.cancel()
                raise RuntimeError("Spidy took too long to answer. Please try again.")

        def _run_qt() -> None:
            try:
                from spidy.ui.app import SpidyApp
                self._ui_app = SpidyApp(
                    bus=self._bus,
                    config=self._settings,
                    loop=loop,
                    start_hidden=start_hidden,
                    on_quit=_on_ui_quit,
                    phone_audio_handler=lambda pcm, sid: _phone_request(self._process_phone_audio(pcm, sid)),
                    phone_message_handler=lambda text, sid: _phone_request(self._process_phone_message(text, sid)),
                    phone_greeting_handler=lambda sid, announcement="": _phone_request(self._process_phone_greeting(sid, announcement)),
                )
                self._ui_app.start()
                exit_code = self._ui_app.run()
                log.info("Qt UI exited with code {code}.", code=exit_code)
            except ImportError as exc:
                log.warning(
                    "Qt UI not available (missing deps): {exc}. "
                    "Running without overlay.",
                    exc=exc,
                )
            except Exception as exc:
                log.warning(
                    "Qt UI failed to start (non-fatal): {exc}. "
                    "Running without overlay.",
                    exc=exc,
                )

        self._ui_thread = threading.Thread(
            target=_run_qt,
            name="SpidyQtUI",
            daemon=True,  # Dies automatically when the main process exits
        )
        self._ui_thread.start()
        log.info("Qt overlay UI thread started.")

    async def _stop(self) -> None:
        """Step 3: Graceful shutdown sequence."""
        if self._state in (LifecycleState.STOPPED, LifecycleState.STOPPING):
            return  # Already shutting down

        # Tear down plugins FIRST so their skills are unregistered cleanly
        if self._plugin_mgr is not None:
            try:
                await self._plugin_mgr.teardown()
            except Exception as exc:  # noqa: BLE001
                log.debug("PluginManager teardown error (non-fatal): {exc}", exc=exc)

        self._transition(LifecycleState.STOPPING)
        log.info("Stopping Spidy...")
        if self._cloud_bridge is not None:
            await self._cloud_bridge.stop()

        # Stop Qt UI (signal quit from asyncio side)
        if self._ui_app is not None:
            try:
                self._ui_app.quit()
            except Exception as exc:
                log.debug("UI quit error (non-fatal): {exc}", exc=exc)

        # Stop Brain↔UI bridge first (it holds brain.* subscriptions)
        if self._brain_ui_bridge is not None:
            self._brain_ui_bridge.stop()

        # ── Stop M14 ContinuousVoiceController ───────────────────────────
        if self._voice_controller is not None:
            try:
                await self._voice_controller.stop()
            except Exception as exc:  # noqa: BLE001
                log.debug("VoiceController stop error (non-fatal): {exc}", exc=exc)

        # Stop Brain
        if self._brain is not None:
            await self._brain.stop()

        # Stop KnowledgeManager
        if self._knowledge_mgr is not None:
            await self._knowledge_mgr.close()

        # Stop LearningManager
        if self._learning_mgr is not None:
            await self._learning_mgr.close()

        # Stop VisionManager
        if self._vision_mgr is not None:
            await self._vision_mgr.close()

        # Stop MemoryManager
        if self._memory_mgr is not None:
            await self._memory_mgr.close()

        # Stop ObserverManager
        if self._observer_mgr is not None:
            await self._observer_mgr.stop()

        # Stop VoiceEngine last (releases audio resources)
        if self._voice_engine is not None:
            await self._voice_engine.stop()

        if self._single_instance_guard is not None:
            try:
                self._single_instance_guard.release()
            except Exception as exc:
                log.debug("Single instance guard release error: {exc}", exc=exc)
            self._single_instance_guard = None

        if self._bus:
            log.debug("Event bus stats: {stats}", stats=self._bus.stats)

        self._transition(LifecycleState.STOPPED)
        self._operational_state = AppLifecycleState.STOPPED
        log.info(
            "Spidy stopped cleanly. Goodbye, {name}.",
            name=self._settings.app.user_name if self._settings else "",
        )

    def _register_signal_handlers(self) -> None:
        """Register OS signal handlers for graceful shutdown on Windows."""
        loop = asyncio.get_running_loop()

        def _handle_signal() -> None:
            log.warning("Interrupt signal received.")
            asyncio.ensure_future(self.request_shutdown())

        # Windows supports SIGINT (CTRL+C) and SIGBREAK (CTRL+Break)
        # SIGTERM is not natively supported on Windows but we try anyway.
        for sig in (signal.SIGINT,):
            try:
                loop.add_signal_handler(sig, _handle_signal)
            except (NotImplementedError, OSError):
                # Windows asyncio event loop may not support add_signal_handler
                # Fall back to the built-in KeyboardInterrupt handling
                log.debug(
                    "Signal handler for {sig} not supported on this platform. "
                    "Using KeyboardInterrupt fallback.",
                    sig=sig,
                )
