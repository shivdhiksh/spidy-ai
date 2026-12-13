"""Render the supplied eye structure in the requested red desktop material."""
from __future__ import annotations
import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from pathlib import Path
from unittest.mock import patch
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication
from spidy.ui.dashboard import DashboardWindow
from spidy.ui.dashboard.base import REF_W
from spidy.ui.dashboard.particle_mask import ParticleMask

app = QApplication.instance() or QApplication([])
out = Path("output/ui")
out.mkdir(parents=True, exist_ok=True)
mask = ParticleMask()
samples = {}
for state in ("idle", "thinking", "speaking"):
    image = QImage(860, 454, QImage.Format.Format_RGBA8888)
    image.fill(Qt.GlobalColor.black)
    painter = QPainter(image)
    mask.paint(painter, 430, 227, 150, 0, .8 if state == "speaking" else 0,
               state=state, elapsed=2, origin=(0, 0))
    painter.end()
    image.save(str(out / f"red-reference-eyes-{state}.png"))
    samples[state] = image
pixels = np.frombuffer(samples["idle"].bits(), np.uint8).reshape(454, 860, 4)
assert np.max(pixels[:, 410:450, :3]) < 20, "The gap between the reference lenses must stay dark"
assert ((pixels[:, :410, 0] > 130) & (pixels[:, :410, 0] > pixels[:, :410, 1]*1.5)).sum() > 3000
assert ((pixels[:, 450:, 0] > 130) & (pixels[:, 450:, 0] > pixels[:, 450:, 1]*1.5)).sum() > 3000
assert samples["thinking"] != samples["idle"]
assert samples["speaking"] != samples["idle"]
with patch("spidy.desktop.phone_call.load_pairing_key", return_value=""):
    window = DashboardWindow(animate=False, weather=(False, 0, 0))
window.stats.stop()
window._w, window._h = 1440, 960
window.k = window._w / REF_W
window.setFixedSize(window._w, window._h)
window._bg = None
window._layout()
window.show()
window.setWindowOpacity(1)
window.hero.set_animating(False)
window.set_state("idle")
window.hero._origin = (0, 0)
app.processEvents()
window.grab().save(str(out / "spidy-red-reference-desktop.png"))
window.close()
print("Red reference eye render, dark center gap, left/right lenses and expressions passed.")
print((out / "spidy-red-reference-desktop.png").resolve())
