"""Unit tests for the Three.js floating hologram overlay (SpideyOverlay)."""

from __future__ import annotations

import json
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("PySide6.QtWebEngineWidgets")

from PySide6.QtCore import QPoint, Qt, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from spidy.ui.overlay_widget import SpideyOverlay, _resolve_local_resource  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_local_resources_resolve():
    assert _resolve_local_resource("overlay_scene.html") is not None
    assert _resolve_local_resource("assets/spidey_mask.jpg") is not None
    assert _resolve_local_resource("vendor/three/build/three.module.js") is not None
    assert _resolve_local_resource("vendor/three/examples/jsm/postprocessing/UnrealBloomPass.js") is not None
    assert _resolve_local_resource("../spidy/ui/app.py") is None


def test_overlay_window_flags_and_transparency(qapp):
    overlay = SpideyOverlay(size=(400, 420))
    flags = overlay.windowFlags()
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.Tool
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert overlay.web_view.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert overlay.web_view.page().backgroundColor() == Qt.GlobalColor.transparent
    overlay.close()


def test_state_and_audio_level_validation(qapp):
    overlay = SpideyOverlay(size=(400, 420))
    for st in ("idle", "listening", "thinking", "speaking"):
        overlay.set_state(st)
        assert overlay._state == st

    with pytest.raises(ValueError):
        overlay.set_state("unknown_state")

    overlay.set_audio_level(-0.5)
    assert overlay._audio_level == 0.0
    overlay.set_audio_level(1.8)
    assert overlay._audio_level == 1.0
    overlay.set_audio_level(0.42)
    assert overlay._audio_level == pytest.approx(0.42)
    overlay.close()


def test_hit_region_excludes_transparent_corners(qapp):
    overlay = SpideyOverlay(size=(400, 400))
    assert overlay._in_mask_hit_region(QPoint(200, 190)) is True
    assert overlay._in_mask_hit_region(QPoint(8, 8)) is False
    assert overlay._in_mask_hit_region(QPoint(392, 392)) is False
    overlay.close()


def test_threejs_scene_samples_mask_and_renders_transparent(qapp):
    overlay = SpideyOverlay(size=(400, 420))
    overlay.show()
    result: dict = {}

    def poll():
        overlay.web_view.page().runJavaScript(
            "window.__SPIDY_READY__ ? JSON.stringify(window.__SPIDY_READY__) : ''",
            on_ready,
        )

    def on_ready(raw):
        if not raw:
            QTimer.singleShot(150, poll)
            return
        result["ready"] = json.loads(raw)
        overlay.set_state("speaking")
        overlay.set_audio_level(0.75)
        QTimer.singleShot(300, finish)

    def finish():
        img = overlay.grab().toImage()
        result["corner_alpha"] = img.pixelColor(5, 5).alpha()
        qapp.quit()

    QTimer.singleShot(300, poll)
    QTimer.singleShot(10000, qapp.quit)
    qapp.exec()
    overlay.close()

    assert result.get("ready", {}).get("ready") is True
    assert 4000 <= result["ready"]["points"] <= 6000
    assert result["corner_alpha"] == 0
