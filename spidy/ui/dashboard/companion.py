"""The selected companion layout, with a crimson material and real desktop controls."""

from __future__ import annotations

import datetime
import html
from collections import deque

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QPushButton, QTextBrowser

from spidy.ui.dashboard import palette as pal
from spidy.ui.dashboard.base import RefWidget, text
from spidy.ui.dashboard.icons import draw_icon
from spidy.ui.dashboard.panels import (
    CENTER,
    MEDIUM,
    MINI_SPHERE,
    NAV_ITEMS,
    RIGHT,
    CommandInput,
    HeaderBar,
    NavRail,
    StatsRow,
    SuggestionList,
    VoiceControls,
    caps,
)

PANEL = QColor("#130e11")
LINE = QColor("#35242a")


def card(p, rect, fill=PANEL, radius=14):
    p.setPen(QPen(LINE, 1))
    p.setBrush(fill)
    p.drawRoundedRect(rect, radius, radius)


class CompanionRail(NavRail):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ref_w, self.ref_h = 220, 928

    def _row(self, i):
        gap = 26 if i >= 3 else 0
        gap += 26 if i >= 9 else 0
        return QRectF(12, 133 + i * 49 + gap, 196, 43)

    def paintEvent(self, _e):
        p = self.begin()
        card(p, QRectF(0, 0, 219, 927), QColor("#160f13"), 16)
        MINI_SPHERE.paint(p, 39, 43, 13, phase=0, level=0, rings=False)
        text(p, QRectF(70, 22, 145, 32), "SPIDY", pal.font(23, MEDIUM, 4), pal.TEXT)
        caps(p, QRectF(70, 54, 144, 18), "Desktop companion", 7.5, pal.MUTED, 0.8)
        for y, label in ((102, "YOUR COMPANION"), (291, "WORKSPACE"), (611, "PERSONAL")):
            caps(p, QRectF(25, y, 175, 20), label, 9, pal.FAINT, 1.4)
        labels = {
            "Home": "Companion",
            "Chat": "Conversation",
            "Applications": "Apps",
            "Code Assistant": "Code",
            "Screen Vision": "Vision",
            "Automation": "Automation",
        }
        for i, (name, icon) in enumerate(NAV_ITEMS):
            r = self._row(i)
            selected = name == self.current
            if selected or self._hover == i:
                card(p, r, QColor("#322029") if selected else QColor("#21171c"), 8)
            col = pal.RED_BRIGHT if selected else pal.SOFT
            draw_icon(p, icon, QRectF(27, r.y() + 12, 20, 20), col)
            text(p, QRectF(59, r.y(), 142, r.height()), labels.get(name, name), pal.font(14), col)
        p.setPen(QPen(LINE, 1))
        p.drawLine(QPointF(22, 842), QPointF(198, 842))
        card(p, QRectF(22, 865, 36, 36), QColor("#342029"), 10)
        text(p, QRectF(22, 865, 36, 36), "S", pal.font(16, MEDIUM), pal.RED_BRIGHT, CENTER)
        text(p, QRectF(70, 861, 140, 24), "Your workspace", pal.font(13), pal.TEXT)
        text(p, QRectF(70, 884, 140, 20), "Personal companion", pal.font(10.5), pal.MUTED)


class CompanionHeader(HeaderBar):
    def __init__(self, city="", parent=None):
        super().__init__(city, parent)
        self.ref_w = 1240

    def paintEvent(self, _e):
        p = self.begin()
        now = datetime.datetime.now()
        period = "morning" if now.hour < 12 else ("afternoon" if now.hour < 18 else "evening")
        caps(p, QRectF(0, 0, 680, 24), "YOUR WORLD, CONNECTED", 10, pal.RED_BRIGHT, 2)
        text(p, QRectF(0, 28, 720, 43), f"Good {period}.", pal.font(31, MEDIUM), pal.TEXT)
        text(p, QRectF(0, 76, 850, 24), self.message, pal.font(14), pal.MUTED)
        text(p, QRectF(930, 23, 285, 34), now.strftime("%I:%M %p"), pal.font(23), pal.TEXT, RIGHT)
        label = "  ·  ".join(self.weather) if self.weather else now.strftime("%A, %B %d")
        text(p, QRectF(880, 63, 335, 24), label, pal.font(12), pal.MUTED, RIGHT)


class CompanionVoice(VoiceControls):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ref_h = 128

    def _mic_rect(self):
        return QRectF(400, 93, 40, 32)

    def _pills(self):
        return {"voice": QRectF(270, 93, 116, 32), "text": QRectF(454, 93, 116, 32)}

    def paintEvent(self, _e):
        p = self.begin()
        states = {
            "idle": ("READY WHEN YOU ARE", "What shall we do?"),
            "wake_ready": ("READY WHEN YOU ARE", "What shall we do?"),
            "listening": ("LISTENING", "I'm listening."),
            "thinking": ("THINKING", "Let me work that out."),
            "working": ("WORKING", "On it."),
            "speaking": ("SPEAKING", "Here's what I found."),
            "error": ("NEEDS ATTENTION", "Let's try that again."),
        }
        small, title = states.get(self.state, states["idle"])
        caps(p, QRectF(0, 0, 840, 20), small, 10, pal.RED_BRIGHT, 2.5, CENTER)
        text(p, QRectF(0, 22, 840, 42), title, pal.font(32), pal.TEXT, CENTER)
        text(
            p,
            QRectF(0, 65, 840, 22),
            "Your apps, ideas, and everyday tasks. All within reach.",
            pal.font(13),
            pal.MUTED,
            CENTER,
        )
        for mode, r in self._pills().items():
            active = self.mode == mode
            card(p, r, QColor("#302029") if active else PANEL, 7)
            text(
                p,
                r,
                "Voice mode" if mode == "voice" else "Text mode",
                pal.font(11.5),
                pal.RED_BRIGHT if active else pal.MUTED,
                CENTER,
            )
        r = self._mic_rect()
        card(p, r, QColor("#3b202a") if self.state == "listening" else PANEL, 8)
        draw_icon(p, "mic", r.adjusted(10, 6, -10, -6), pal.RED_BRIGHT)


class Composer(RefWidget):
    mic_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(780, 66, parent)
        self.edit = CommandInput(self)
        self.edit.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.edit.setPlaceholderText("Ask Spidy anything…")
        self.edit.show()
        self.mic = QPushButton(self)
        self.send = QPushButton(self)
        self.mic.setToolTip("Start listening")
        self.send.setToolTip("Send message")
        self.mic.setAccessibleName("Start listening")
        self.send.setAccessibleName("Send message")
        self.mic.clicked.connect(self.mic_clicked)
        self.send.clicked.connect(self.edit._send)

    def set_k(self, k):
        super().set_k(k)
        from PySide6.QtGui import QIcon

        from spidy.ui.dashboard.icons import icon_pixmap

        self.edit.setGeometry(round(58 * k), round(8 * k), round(652 * k), round(50 * k))
        self.edit.setStyleSheet(
            f"QLineEdit {{border:0;background:transparent;color:#f5edf0;"
            f"font-family:'Segoe UI';font-size:{max(11, round(17 * k))}px;"
            "selection-background-color:#a52a47;}"
        )
        for b, x, icon in ((self.mic, 10, "mic"), (self.send, 720, "send")):
            b.setGeometry(round(x * k), round(10 * k), round(46 * k), round(46 * k))
            b.setIcon(
                QIcon(
                    icon_pixmap(
                        icon,
                        QColor("#120b0e") if b is self.send else pal.MUTED,
                        max(16, round(22 * k)),
                    )
                )
            )
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            color = "#ff476a" if b is self.send else "transparent"
            b.setStyleSheet(
                f"QPushButton {{background:{color};border:0;border-radius:{round(10 * k)}px;}}"
                "QPushButton:hover {background:#9e354d;}"
            )

    def paintEvent(self, _e):
        p = self.begin()
        card(p, QRectF(0.5, 0.5, 779, 65), PANEL, 15)


class ConversationPanel(RefWidget):
    def __init__(self, parent=None):
        super().__init__(350, 360, parent)
        self.items = deque(maxlen=200)
        self.view = QTextBrowser(self)
        self.view.setFrameShape(QTextBrowser.Shape.NoFrame)
        self.view.setOpenExternalLinks(False)
        self._refresh()

    def set_k(self, k):
        super().set_k(k)
        self.view.setGeometry(0, round(48 * k), round(350 * k), round(310 * k))
        self.view.setStyleSheet(
            f"QTextBrowser {{background:transparent;border:0;color:#eee6e9;"
            f"font-family:'Segoe UI';font-size:{max(11, round(15 * k))}px;}}"
            "QScrollBar:vertical {background:transparent;width:5px;}"
            "QScrollBar::handle:vertical {background:#58343f;min-height:24px;}"
            "QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}"
        )
        self._refresh()

    def _refresh(self):
        if not self.items:
            self.view.setHtml(
                "<p style='color:#a8929b'>Your conversation starts here.</p>"
                "<p style='color:#a8929b'>Say “Hey Spidy” or send a message below.</p>"
            )
            return
        blocks = []
        for role, message in self.items:
            user = role.lower() in ("user", "you")
            color = "#a8929b" if user else "#ff637e"
            label = "YOU" if user else "SPIDY"
            body = html.escape(message).replace("\n", "<br>")
            blocks.append(
                f"<table width='100%' cellspacing='0' cellpadding='{max(8, round(12 * self.k))}' "
                "style='margin-bottom:12px;background:#21161b'><tr><td>"
                f"<span style='color:{color};font-size:10px'>{label}</span><br>"
                f"<span style='color:#f2e9ed'>{body}</span></td></tr></table><br>"
            )
        self.view.setHtml("".join(blocks))
        self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().maximum())

    def add(self, role, msg):
        self.items.append((role, msg))
        self._refresh()

    def paintEvent(self, _e):
        p = self.begin()
        text(p, QRectF(0, 0, 240, 32), "Conversation", pal.font(19, MEDIUM), pal.TEXT)
        text(p, QRectF(265, 0, 85, 32), "Today", pal.font(11), pal.MUTED, RIGHT)


class PhoneCard(RefWidget):
    call = Signal()

    def __init__(self, parent=None):
        super().__init__(350, 96, parent)
        self.status = "Connect your phone"
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Call SPIDY Phone")

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.call.emit()

    def paintEvent(self, _e):
        p = self.begin()
        card(p, QRectF(0.5, 0.5, 349, 95), QColor("#21151b"), 12)
        draw_icon(p, "phone", QRectF(16, 31, 28, 28), pal.RED_BRIGHT)
        text(p, QRectF(58, 18, 236, 28), "Spidy Phone", pal.font(16, MEDIUM), pal.TEXT)
        text(p, QRectF(58, 49, 236, 22), self.status, pal.font(11), pal.MUTED)
        draw_icon(p, "chevron", QRectF(316, 36, 18, 22), pal.RED_BRIGHT)


class WorkspaceSuggestions(SuggestionList):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ref_w, self.ref_h = 350, 210

    def _row(self, i):
        return QRectF(0, 37 + i * 28, 350, 27)

    def paintEvent(self, _e):
        from spidy.ui.dashboard.panels import SUGGESTIONS

        p = self.begin()
        text(
            p,
            QRectF(0, 0, 350, 27),
            "Working on it" if self.goal else "Make something happen",
            pal.font(15, MEDIUM),
            pal.TEXT,
        )
        rows = [(None, desc, status) for desc, status in self.steps] if self.goal else SUGGESTIONS
        for i, (icon, label, cmd) in enumerate(rows[:6]):
            r = self._row(i)
            if self.goal:
                icon = "check" if cmd == "done" else "bolt"
            col = pal.RED_BRIGHT if i == self._hover else pal.MUTED
            draw_icon(p, icon, QRectF(0, r.y() + 6, 16, 16), col)
            text(p, QRectF(27, r.y(), 297, r.height()), label, pal.font(12.5), pal.SOFT)
            draw_icon(p, "chevron", QRectF(332, r.y() + 6, 14, 14), col)


class SystemBar(StatsRow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ref_w, self.ref_h = 1240, 54

    def set_animating(self, on):
        # Values are refreshed by StatsWorker; the compact footer needs no radar timer.
        self._t.stop()

    def paintEvent(self, _e):
        p = self.begin()
        p.setPen(QPen(LINE, 1))
        p.drawLine(QPointF(0, 0), QPointF(1240, 0))
        draw_icon(p, "monitor", QRectF(0, 20, 18, 18), pal.MUTED)
        text(p, QRectF(29, 11, 310, 34), self.host or "Your desktop", pal.font(12), pal.MUTED)
        for i, (key, label) in enumerate(self.COLS):
            x = 400 + i * 145
            v = self.vals[key]
            text(p, QRectF(x, 11, 56, 34), label, pal.font(11), pal.MUTED)
            text(
                p,
                QRectF(x + 58, 11, 70, 34),
                "—" if v is None else f"{v:.0f}%",
                pal.font(13),
                pal.RED_BRIGHT if v is not None and v >= 85 else pal.TEXT,
            )
        text(
            p,
            QRectF(1050, 11, 175, 34),
            "Network online" if self.online else "Network offline",
            pal.font(12),
            pal.MUTED,
            RIGHT,
        )


class CompanionShortcuts(RefWidget):
    command = Signal(str)
    ITEMS = [
        ("code", "Create a website", "__page__:Code Assistant"),
        ("folder", "Find a file", "__page__:Files"),
        ("apps", "Open an app", "__page__:Applications"),
    ]

    def __init__(self, parent=None):
        super().__init__(780, 36, parent)

    def _slot(self, i):
        return QRectF(i * 260, 0, 250, 36)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            for i, (_, _, command) in enumerate(self.ITEMS):
                if self._slot(i).contains(self.ref_pos(e)):
                    self.command.emit(command)

    def paintEvent(self, _e):
        p = self.begin()
        for i, (icon, label, _) in enumerate(self.ITEMS):
            r = self._slot(i)
            draw_icon(p, icon, QRectF(r.x() + 26, 9, 17, 17), pal.MUTED)
            text(p, QRectF(r.x() + 52, 0, 190, 36), label, pal.font(12), pal.MUTED)
