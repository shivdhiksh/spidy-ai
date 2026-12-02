"""Render the real dashboard and pet-to-eye transition without starting AI/phone services."""

from __future__ import annotations

import os

os.environ["QT_QPA_PLATFORM"] = "windows"
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

from spidy.ui.dashboard import DashboardWindow
from spidy.ui.dashboard.base import REF_H, REF_W
from spidy.ui.morph import HUD_AT, TOTAL, MorphOverlay, sample_dots

app = QApplication.instance() or QApplication([])
out = Path("output/ui")
out.mkdir(parents=True, exist_ok=True)
with (
    patch("spidy.desktop.phone_call.load_pairing_key", return_value=""),
    patch("spidy.ui.dashboard.stats.StatsWorker.start"),
):
    window = DashboardWindow(animate=False, always_on_top=False)
window._w, window._h = int(REF_W), int(REF_H)
window.k = 1
window.setFixedSize(window._w, window._h)
window._layout()
window.setWindowOpacity(1)
window.hero.set_animating(False)
app.processEvents()
dashboard = window.grab()
dashboard.save(str(out / "spidy-companion-red-desktop.png"))
window.add_message("user", "Hello Spidy")
window.add_message("assistant", "Ready when you are. What shall we do?")
window.grab().save(str(out / "spidy-companion-red-conversation.png"))
window.show_page("Chat")
window.grab().save(str(out / "spidy-companion-red-chat.png"))
window.show_page("Home")

pet = QImage(80, 120, QImage.Format.Format_ARGB32)
pet.fill(Qt.GlobalColor.transparent)
p = QPainter(pet)
p.setBrush(QColor("#ee244c"))
p.drawEllipse(10, 3, 60, 60)
p.drawRoundedRect(20, 58, 40, 60, 12, 12)
p.end()
dots = sample_dots(pet, QPointF(60, 780), step=3)
target = QPointF(
    window.hero.x() + window.hero.width() / 2, window.hero.y() + window.hero.height() / 2
)
radius = window.hero.SPHERE_R * window.k
overlay = MorphOverlay(dots, target, radius, ring=(QPointF(768, 480), 340))
overlay.setGeometry(0, 0, int(REF_W), int(REF_H))
for n in (15, 29, 35, 45):
    t = n * TOTAL / 45
    frame = QImage(int(REF_W), int(REF_H), QImage.Format.Format_RGB32)
    frame.fill(QColor("#0c090b"))
    p = QPainter(frame)
    if t >= HUD_AT:
        p.setOpacity(min(1, (t - HUD_AT) / 0.17))
        p.drawPixmap(0, 0, dashboard)
    p.end()
    overlay.t = t
    p = QPainter(frame)
    overlay.render(p, QPoint())
    p.end()
    frame.scaled(
        960, 600, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    ).save(str(out / f"spidy-red-opening-{n}.png"))
window.stats.stop()
window.close()
overlay.close()
print("Rendered native dashboard, chat and red eye-opening animation.")
