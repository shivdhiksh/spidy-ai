"""
overlay_widget.py -- Floating 3D Holographic Spider-Man Mask Overlay
====================================================================
Frameless, always-on-top, transparent PySide6 QWidget hosting a QWebEngineView
with a Three.js point-cloud hologram sampled directly from ``assets/spidey_mask.jpg``.

Features
--------
- Frameless, translucent, always-on-top tool window.
- Custom ``QWebEngineUrlSchemeHandler`` (``spidey://local/...``) registered before
  ``QApplication`` creation, with an automatic ``127.0.0.1`` loopback HTTP fallback
  if instantiated inside an already-running ``QApplication``—zero CORS issues.
- Left-click & drag anywhere on the mask silhouette to move the overlay; empty
  transparent outer regions automatically pass mouse clicks through to underlying
  desktop windows on Windows.
- Clean ``set_state(state)`` and ``set_audio_level(level)`` Python->JS bridge.
"""

from __future__ import annotations

import ctypes
import functools
import http.server
import json
import mimetypes
import sys
import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QBuffer, QByteArray, QEvent, QIODevice, QPoint, Qt, QTimer, QUrl
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from PySide6.QtWebEngineCore import (
    QWebEngineSettings,
    QWebEngineUrlRequestJob,
    QWebEngineUrlScheme,
    QWebEngineUrlSchemeHandler,
)
from PySide6.QtWebEngineWidgets import QWebEngineView

_UI_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _UI_DIR.parent.parent
_SCENE_HTML = _UI_DIR / "overlay_scene.html"
_VENDOR_DIR = _UI_DIR / "vendor"
_ASSETS_DIR = _PROJECT_ROOT / "assets"

_SCHEME_NAME = b"spidey"
_SCHEME_REGISTERED = False


def _ensure_scheme_registered() -> bool:
    """Register the custom ``spidey://`` URL scheme if ``QApplication`` does not exist yet."""
    global _SCHEME_REGISTERED
    if _SCHEME_REGISTERED:
        return True
    if QApplication.instance() is not None:
        return False
    scheme = QWebEngineUrlScheme(_SCHEME_NAME)
    scheme.setSyntax(QWebEngineUrlScheme.Syntax.Host)
    scheme.setFlags(
        QWebEngineUrlScheme.Flag.SecureScheme
        | QWebEngineUrlScheme.Flag.LocalAccessAllowed
        | QWebEngineUrlScheme.Flag.CorsEnabled
    )
    QWebEngineUrlScheme.registerScheme(scheme)
    _SCHEME_REGISTERED = True
    return True


# Register early when imported as main/first module so QWebEngineUrlSchemeHandler works natively.
_ensure_scheme_registered()

mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/html", ".html")
mimetypes.add_type("image/jpeg", ".jpg")
mimetypes.add_type("image/png", ".png")


def _resolve_local_resource(rel_path: str) -> Optional[Path]:
    """Safely resolve a requested relative path to ``overlay_scene.html``, ``vendor/``, or ``assets/``."""
    clean = rel_path.lstrip("/").split("?", 1)[0].split("#", 1)[0]
    if not clean or clean == "overlay_scene.html":
        return _SCENE_HTML if _SCENE_HTML.is_file() else None
    if clean.startswith("vendor/"):
        target = (_UI_DIR / clean).resolve()
        if str(target).startswith(str(_VENDOR_DIR.resolve())) and target.is_file():
            return target
    if clean.startswith("assets/"):
        sub = clean[len("assets/"):]
        target = (_ASSETS_DIR / sub).resolve()
        if str(target).startswith(str(_ASSETS_DIR.resolve())) and target.is_file():
            return target
    return None


class _SpideySchemeHandler(QWebEngineUrlSchemeHandler):
    """Serves ``spidey://local/...`` directly from local files with proper MIME types."""

    def requestStarted(self, job: QWebEngineUrlRequestJob) -> None:
        path = _resolve_local_resource(job.requestUrl().path())
        if path is None:
            job.fail(QWebEngineUrlRequestJob.Error.UrlNotFound)
            return
        mime, _ = mimetypes.guess_type(str(path))
        mime = mime or "application/octet-stream"
        data = path.read_bytes()
        buf = QBuffer(job)
        buf.setData(QByteArray(data))
        buf.open(QIODevice.OpenModeFlag.ReadOnly)
        job.reply(mime.encode("ascii"), buf)


class _QuietHandler(http.server.BaseHTTPRequestHandler):
    """Lightweight loopback fallback server when QApplication predates module import."""

    def do_GET(self) -> None:  # noqa: N802
        path = _resolve_local_resource(self.path)
        if path is None:
            self.send_error(404)
            return
        mime, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, _format: str, *args) -> None:  # noqa: D401
        return


_LOOPBACK_URL: Optional[str] = None
_LOOPBACK_LOCK = threading.Lock()


def _get_loopback_base_url() -> str:
    global _LOOPBACK_URL
    with _LOOPBACK_LOCK:
        if _LOOPBACK_URL is None:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            _LOOPBACK_URL = f"http://127.0.0.1:{port}"
        return _LOOPBACK_URL


class SpideyOverlay(QWidget):
    """
    Frameless, transparent, always-on-top 3D holographic Spider-Man mask overlay.

    Parameters
    ----------
    size:
        Window dimensions ``(width, height)`` in pixels. Defaults to ``(420, 440)``.
    parent:
        Optional parent widget.
    """

    VALID_STATES = ("idle", "listening", "thinking", "speaking")

    def __init__(self, size: tuple[int, int] = (420, 440), parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._state = "idle"
        self._audio_level = 0.0
        self._loaded = False
        self._dragging = False
        self._drag_offset = QPoint()
        self._click_through = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setStyleSheet("background: transparent;")
        self.resize(*size)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.web_view = QWebEngineView(self)
        self.web_view.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.web_view.setStyleSheet("background: transparent;")
        self.web_view.page().setBackgroundColor(Qt.GlobalColor.transparent)

        settings = self.web_view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)

        self._scheme_handler: Optional[_SpideySchemeHandler] = None
        if _SCHEME_REGISTERED:
            profile = self.web_view.page().profile()
            if profile.urlSchemeHandler(_SCHEME_NAME) is None:
                self._scheme_handler = _SpideySchemeHandler(profile)
                profile.installUrlSchemeHandler(_SCHEME_NAME, self._scheme_handler)
            entry_url = QUrl("spidey://local/overlay_scene.html")
        else:
            entry_url = QUrl(f"{_get_loopback_base_url()}/overlay_scene.html")

        self.web_view.loadFinished.connect(self._on_load_finished)
        self.web_view.installEventFilter(self)
        layout.addWidget(self.web_view)

        self.web_view.load(entry_url)

        # Hover timer toggles OS click-through outside the central mask silhouette so empty
        # transparent areas never block clicks on underlying desktop windows.
        self._hover_timer = QTimer(self)
        self._hover_timer.setInterval(40)
        self._hover_timer.timeout.connect(self._update_hit_passthrough)
        if sys.platform == "win32":
            self._hover_timer.start()

    # ── Public Voice Assistant Bridge ────────────────────────────────────────

    def set_state(self, state: str) -> None:
        """Set assistant state: ``'idle'``, ``'listening'``, ``'thinking'``, or ``'speaking'``."""
        norm = (state or "idle").strip().lower()
        if norm not in self.VALID_STATES:
            raise ValueError(f"Unsupported state {state!r}; expected one of {self.VALID_STATES}")
        self._state = norm
        if self._loaded:
            self.web_view.page().runJavaScript(
                f"window.spideySetState && window.spideySetState({json.dumps(norm)});"
            )

    def set_audio_level(self, level: float) -> None:
        """Update real-time audio amplitude (``0.0`` to ``1.0``) for 60 FPS particle & bloom animation."""
        clamped = max(0.0, min(1.0, float(level)))
        self._audio_level = clamped
        if self._loaded:
            self.web_view.page().runJavaScript(
                f"window.spideySetAudioLevel && window.spideySetAudioLevel({clamped:.4f});"
            )

    # ── Internal Qt & Drag Handling ──────────────────────────────────────────

    def _on_load_finished(self, ok: bool) -> None:
        self._loaded = bool(ok)
        if ok:
            self.set_state(self._state)
            self.set_audio_level(self._audio_level)

    def _in_mask_hit_region(self, local_pos: QPoint) -> bool:
        """Elliptical hit region matching the central Spider-Man mask silhouette."""
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        nx = (local_pos.x() - w * 0.5) / (w * 0.34)
        ny = (local_pos.y() - h * 0.48) / (h * 0.37)
        return (nx * nx + ny * ny) <= 1.0

    def _set_win_click_through(self, passthrough: bool) -> None:
        if sys.platform != "win32" or passthrough == self._click_through:
            return
        hwnd = int(self.winId())
        GWL_EXSTYLE = -20
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_LAYERED = 0x00080000
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        if passthrough:
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_TRANSPARENT | WS_EX_LAYERED)
        else:
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style & ~WS_EX_TRANSPARENT)
        self._click_through = passthrough

    def _update_hit_passthrough(self) -> None:
        if not self.isVisible() or self._dragging:
            return
        local = self.mapFromGlobal(QCursor.pos())
        inside_window = self.rect().contains(local)
        over_mask = inside_window and self._in_mask_hit_region(local)
        self._set_win_click_through(not over_mask)

    def eventFilter(self, watched, event) -> bool:
        etype = event.type()
        if etype == QEvent.Type.ChildAdded and event.child() is not None:
            event.child().installEventFilter(self)
        elif etype == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            local = self.mapFromGlobal(event.globalPosition().toPoint())
            if self._in_mask_hit_region(local):
                self._dragging = True
                self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                return True
        elif etype == QEvent.Type.MouseMove and self._dragging:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            return True
        elif etype == QEvent.Type.MouseButtonRelease and self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.unsetCursor()
            return True
        return super().eventFilter(watched, event)


def run_demo() -> None:
    """Standalone demo cycling through all 4 assistant states with simulated audio levels."""
    import math
    import time

    app = QApplication.instance() or QApplication(sys.argv)
    overlay = SpideyOverlay(size=(440, 460))

    screen = app.primaryScreen().availableGeometry()
    overlay.move(screen.right() - overlay.width() - 40, screen.bottom() - overlay.height() - 40)
    overlay.show()

    states = ["idle", "listening", "thinking", "speaking"]
    start = time.monotonic()

    def tick() -> None:
        elapsed = time.monotonic() - start
        idx = int(elapsed // 4.0) % len(states)
        state = states[idx]
        if state != overlay._state:
            overlay.set_state(state)
            print(f"[SpideyOverlay demo] state -> {state}")

        if state == "idle":
            level = 0.05 + 0.05 * math.sin(elapsed * 2.0)
        elif state == "listening":
            level = 0.35 + 0.45 * abs(math.sin(elapsed * 5.2))
        elif state == "thinking":
            level = 0.25 + 0.25 * abs(math.sin(elapsed * 3.0))
        else:
            # Speech-like multi-harmonic cadence
            level = min(1.0, max(0.1, 0.45 + 0.40 * math.sin(elapsed * 9.0) * math.cos(elapsed * 3.7)))
        overlay.set_audio_level(level)

    timer = QTimer(overlay)
    timer.setInterval(16)  # ~60 FPS updates
    timer.timeout.connect(tick)
    timer.start()

    sys.exit(app.exec())


if __name__ == "__main__":
    run_demo()
