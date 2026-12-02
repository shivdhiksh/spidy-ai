"""
The dashboard face: a rotating sphere of light dots inside HUD rings (tick ring, dotted ring, dashed arcs,
red accent arcs) over a faint grid. Drawn live from a few thousand points, so it can react to Spidy's state.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPolygonF, QRadialGradient

CYAN = (64, 204, 232)
RED = (222, 44, 56)
AMBER = (255, 184, 48)
_BINS = 6                       # depth layers: far dots are small and dim, near dots big and bright


def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def _c(rgb, a: float) -> QColor:
    return QColor(rgb[0], rgb[1], rgb[2], max(0, min(255, int(a))))


def _hsv(h: float, s: float, v: float, a: float) -> QColor:
    c = QColor.fromHsvF(h % 1.0, s, v)
    c.setAlpha(max(0, min(255, int(a))))
    return c


class DotBlob:
    """
    The Cosmic Violet face: a clean 3D ball of glowing dots that turns slowly and *waves with the voice*.

    ``level`` (0..1, live loudness of Spidy's or the user's voice) pushes travelling bulges across the
    surface, so the shape squashes and swells in time with each word and settles back to a calm ball
    in silence. Same ``paint`` signature as :class:`DotSphere`, so it is a drop-in replacement.
    """

    HUE_TOP, HUE_BOTTOM = 0.58, 0.73          # blue at the top fading to violet at the bottom
    _BANDS = 4                                  # colour bands (top -> bottom) x depth bins

    def __init__(self, points: int = 2400) -> None:
        self.pts = _fibonacci_sphere(points)

    def paint(self, p: QPainter, cx: float, cy: float, radius: float, phase: float, level: float,
              tilt: tuple[float, float] = (0.0, 0.0), state: str = "idle", k: float = 1.0,
              rings: bool = False, grid_rect: QRectF | None = None) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        h0, h1 = self.HUE_TOP, self.HUE_BOTTOM
        if state == "error":
            h0, h1 = 0.08, 0.02                               # amber -> red
        elif state in ("thinking", "working"):
            shift = 0.04 * math.sin(phase * 2.2)              # gentle colour breathing while it works
            h0, h1 = h0 + 0.06 + shift, h1 + 0.08 + shift
        self._glow(p, cx, cy, radius, level, h1)
        self._dots(p, cx, cy, radius, phase, level, tilt, h0, h1, k, state)
        p.restore()

    @staticmethod
    def _glow(p: QPainter, cx: float, cy: float, radius: float, level: float, hue: float) -> None:
        g = QRadialGradient(QPointF(cx, cy), radius * 1.75)
        g.setColorAt(0.0, _hsv(hue, 0.75, 0.9, 70 + 70 * level))
        g.setColorAt(0.45, _hsv(hue - 0.06, 0.8, 0.8, 26 + 34 * level))
        g.setColorAt(1.0, _hsv(hue, 0.8, 0.6, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QPointF(cx, cy), radius * 1.75, radius * 1.75)

    def _dots(self, p, cx, cy, radius, phase, level, tilt, h0, h1, k, state) -> None:
        x, y, z = self.pts[:, 0], self.pts[:, 1], self.pts[:, 2]
        # voice: smooth bulges travelling round the ball; a slow breath when quiet
        wave = (0.10 * np.sin(3 * x + phase * 2.1) * np.cos(2 * y - phase * 1.3)
                + 0.07 * np.sin(5 * z + 4 * y + phase * 3.0)
                + 0.05 * np.sin(7 * x - 3 * z - phase * 4.2))
        breath = 0.015 * math.sin(phase * 0.8)
        if state in ("thinking", "working"):
            breath += 0.03 * math.sin(phase * 3.0)
        r = 1.0 + breath + 0.035 * level + level * 0.42 * wave     # gentle: a soft swell, not a wobble
        x, y, z = x * r, y * r, z * r
        yaw = phase * (0.22 + 0.08 * level) + math.radians(tilt[0]) * 2.5
        pitch = 0.35 + math.radians(tilt[1]) * 2.5
        cyw, syw, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        x1, z1 = x * cyw + z * syw, -x * syw + z * cyw
        y2, z2 = y * cp - z1 * sp, y * sp + z1 * cp
        persp = 1.0 / (1.0 - 0.2 * z2)
        sx, sy = cx + x1 * persp * radius, cy + y2 * persp * radius
        depth = np.clip((z2 + 1.25) / 2.5, 0, 0.999)
        dbin = (depth * _BINS).astype(int)
        band = np.clip(((y2 + 1.1) / 2.2 * self._BANDS).astype(int), 0, self._BANDS - 1)
        bright = 0.9 + 0.25 * level
        pen = QPen()
        pen.setCapStyle(Qt.PenCapStyle.SquareCap)
        for b in range(_BINS):
            t = (b + 0.5) / _BINS
            pen.setWidthF((1.0 + 2.6 * t) * k)
            for c in range(self._BANDS):
                sel = (dbin == b) & (band == c)
                if not sel.any():
                    continue
                hue = h0 + (h1 - h0) * (c + 0.5) / self._BANDS
                pen.setColor(_hsv(hue, 0.72 - 0.3 * t, 1.0, (70 + 185 * t ** 1.2) * bright))
                p.setPen(pen)
                p.drawPoints(QPolygonF([QPointF(a, d) for a, d in zip(sx[sel].tolist(), sy[sel].tolist())]))


class DotSphere:
    """Paints the sphere and its rings; holds no widget state (the caller supplies phase, level and tilt)."""

    def __init__(self, points: int = 1500) -> None:
        self.pts = _fibonacci_sphere(points)

    def paint(self, p: QPainter, cx: float, cy: float, radius: float, phase: float, level: float,
              tilt: tuple[float, float] = (0.0, 0.0), state: str = "idle", k: float = 1.0,
              rings: bool = True, grid_rect: QRectF | None = None) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        accent = AMBER if state == "error" else CYAN
        if grid_rect is not None:
            self._grid(p, grid_rect, k)
        self._glow(p, cx, cy, radius, level, accent)
        self._dots(p, cx, cy, radius, phase, level, tilt, accent, k)
        if rings:
            self._rings(p, cx, cy, radius, phase, level, state, accent, k)
        p.restore()

    # -- layers
    @staticmethod
    def _grid(p: QPainter, r: QRectF, k: float) -> None:
        p.setPen(QPen(_c(CYAN, 11), 1.0))
        step = 60 * k
        x = r.left() + (r.width() / 2) % step
        while x < r.right():
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            x += step
        y = r.top() + (r.height() / 2) % step
        while y < r.bottom():
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            y += step

    @staticmethod
    def _glow(p: QPainter, cx: float, cy: float, radius: float, level: float, accent) -> None:
        g = QRadialGradient(QPointF(cx, cy), radius * 1.05)
        g.setColorAt(0.0, _c(accent, 70 + 90 * level))
        g.setColorAt(0.6, _c(accent, 22 + 30 * level))
        g.setColorAt(1.0, _c(accent, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(QPointF(cx, cy), radius * 1.05, radius * 1.05)

    def _dots(self, p, cx, cy, radius, phase, level, tilt, accent, k) -> None:
        yaw = phase * (0.30 + 0.5 * level) + math.radians(tilt[0]) * 2.5
        pitch = 0.32 + math.radians(tilt[1]) * 2.5
        cy_, sy_, cx_, sx_ = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        x, y, z = self.pts[:, 0], self.pts[:, 1], self.pts[:, 2]
        x1, z1 = x * cy_ + z * sy_, -x * sy_ + z * cy_            # spin around the vertical axis
        y2, z2 = y * cx_ - z1 * sx_, y * sx_ + z1 * cx_           # tilt toward the viewer
        persp = 1.0 / (1.0 - 0.18 * z2)
        sx, sy = cx + x1 * persp * radius, cy + y2 * persp * radius
        depth = np.clip((z2 + 1) * 0.5, 0, 0.999)
        bins = (depth * _BINS).astype(int)
        base_a = 0.55 + 0.45 * level
        pen = QPen()
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        for b in range(_BINS):
            sel = bins == b
            if not sel.any():
                continue
            t = (b + 0.5) / _BINS
            pen.setColor(_c(accent, (45 + 200 * t) * base_a))
            pen.setWidthF((1.1 + 2.9 * t) * k)
            p.setPen(pen)
            p.drawPoints(QPolygonF([QPointF(a, c) for a, c in zip(sx[sel].tolist(), sy[sel].tolist())]))

    @staticmethod
    def _rings(p, cx, cy, radius, phase, level, state, accent, k) -> None:
        spin = 0.5 + 3.0 * level + (1.2 if state in ("thinking", "working") else 0.0)
        centre = QPointF(cx, cy)
        # tick ring
        r_out, tick = radius * 1.46, 7 * k
        p.setPen(QPen(_c(accent, 150), 1.3 * k, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for i in range(120):
            a = math.radians(i * 3 + phase * 2.0)
            c, s = math.cos(a), math.sin(a)
            long_tick = 1.5 if i % 5 == 0 else 1.0
            p.drawLine(QPointF(cx + c * (r_out - tick * long_tick), cy + s * (r_out - tick * long_tick)),
                       QPointF(cx + c * r_out, cy + s * r_out))
        # dotted ring
        p.setPen(QPen(_c(accent, 70), 1.6 * k, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        r_dot = radius * 1.34
        p.drawPoints(QPolygonF([QPointF(cx + math.cos(math.radians(a)) * r_dot, cy + math.sin(math.radians(a)) * r_dot)
                                for a in range(0, 360, 2)]))

        def arcs(r_rel: float, base: float, spans, width: float, color, alpha: int, direction: int) -> None:
            r = radius * r_rel
            p.setPen(QPen(_c(color, alpha), width * k, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            rect = QRectF(cx - r, cy - r, 2 * r, 2 * r)
            for start, span in spans:
                a = (base * direction + start) % 360
                p.drawArc(rect, int(a * 16), int(span * 16))

        arcs(1.27, phase * 9 * spin, ((8, 22), (70, 12), (130, 30), (215, 10), (255, 26), (320, 14)), 2.0, accent, 215, 1)
        arcs(1.22, phase * 6 * spin, ((30, 9), (160, 16), (280, 8)), 1.4, RED if state != "error" else AMBER, 190, -1)
        arcs(1.12, phase * 11 * spin, ((100, 50), (260, 34)), 1.2, RED if state != "error" else AMBER, 130, 1)
        arcs(1.06, phase * 4 * spin, ((0, 120), (180, 90)), 0.9, accent, 70, -1)


_MASK_ASSET = Path(__file__).resolve().parents[3] / "assets" / "spidey_mask.jpg"


def _sample_spidey_mask_image(dense: bool = True):
    """
    Sample bright holographic dots directly from ``assets/spidey_mask.jpg`` at high resolution
    (420x420) and completely fill the inner layer of both eye lenses with glowing 3D dots.

    Returns ``(pts [N,3], lum [N], lr [N], is_eye [N], is_inner_eye [N], alpha [N], seed [N])``.
    """
    img = QImage(str(_MASK_ASSET))
    if img.isNull():
        return None

    S = 420
    scaled = img.scaled(S, S, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
    rgba = scaled.convertToFormat(QImage.Format.Format_RGBA8888)
    arr = np.frombuffer(rgba.constBits(), dtype=np.uint8, count=S * S * 4).reshape((S, S, 4)).astype(np.float32)
    lum_map = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # 5x5 local mean luminance to isolate crisp dots, web arches & eye borders from dark haze
    pad = np.pad(lum_map, 2, mode="edge")
    local_mean = sum(pad[dy:dy + S, dx:dx + S] for dy in range(5) for dx in range(5)) / 25.0

    ys_inner = slice(2, S - 2)
    xs_inner = slice(2, S - 2)
    L_in = lum_map[ys_inner, xs_inner]
    M_in = local_mean[ys_inner, xs_inner]
    sel_mask = ((L_in > 44.0) & ((L_in - M_in) > 4.2)) | (L_in > 102.0)
    iy, ix = np.where(sel_mask)
    if len(ix) == 0:
        return None
    ix = ix + 2
    iy = iy + 2
    Ls = lum_map[iy, ix]

    max_mask_pts = 7600 if dense else 380
    if len(ix) > max_mask_pts:
        bright_idx = np.where(Ls > 145.0)[0]
        rest_idx = np.where(Ls <= 145.0)[0]
        if not dense:
            step = max(1, len(ix) // max_mask_pts)
            keep = np.arange(0, len(ix), step)[:max_mask_pts]
        else:
            budget = max(1400, max_mask_pts - len(bright_idx))
            if len(rest_idx) > budget:
                pick = np.linspace(0, len(rest_idx) - 1, budget, dtype=int)
                rest_idx = rest_idx[pick]
            keep = np.concatenate([bright_idx, rest_idx])
        ix, iy, Ls = ix[keep], iy[keep], Ls[keep]

    min_x, max_x = float(ix.min()), float(ix.max())
    min_y, max_y = float(iy.min()), float(iy.max())
    cx_img = 0.5 * (min_x + max_x)
    cy_img = 0.5 * (min_y + max_y)
    half_w = max(1.0, 0.5 * (max_x - min_x))
    half_h = max(1.0, 0.5 * (max_y - min_y))
    aspect = half_w / half_h

    # Flood-fill both dark inner eye cavities cleanly and populate a dense 3D dot-matrix inside
    inner_iy, inner_ix = [], []
    for side in (-1, 1):
        sx_seed = int(round(cx_img + side * 0.42 * half_w))
        sy_seed = int(round(cy_img + 0.34 * half_h))
        if not (0 <= sx_seed < S and 0 <= sy_seed < S):
            continue
        visited = np.zeros((S, S), dtype=bool)
        q = deque([(sy_seed, sx_seed)])
        visited[sy_seed, sx_seed] = True
        eye_pixels = []
        while q:
            yy, xx = q.popleft()
            eye_pixels.append((yy, xx))
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny_, nx_ = yy + dy, xx + dx
                if 0 <= ny_ < S and 0 <= nx_ < S and not visited[ny_, nx_]:
                    nx_n = (nx_ - cx_img) / half_w
                    ny_n = (ny_ - cy_img) / half_h
                    if 0.06 < abs(nx_n) < 0.76 and -0.14 < ny_n < 0.66 and lum_map[ny_, nx_] < 88.0:
                        visited[ny_, nx_] = True
                        q.append((ny_, nx_))
        if dense:
            # Dense staggered holographic dot-matrix filling the entire eye cavity
            for yy, xx in eye_pixels:
                if (yy % 3 == 0 and xx % 3 == 0) or (yy % 3 == 1 and xx % 3 == 2):
                    inner_iy.append(yy)
                    inner_ix.append(xx)
        else:
            for yy, xx in eye_pixels:
                if yy % 7 == 0 and xx % 7 == 0:
                    inner_iy.append(yy)
                    inner_ix.append(xx)

    # Combine sampled mask/rim points + filled inner eye lens dot matrix
    n_mask = len(ix)
    n_eye_fill = len(inner_ix)
    if n_eye_fill > 0:
        all_ix = np.concatenate([ix, np.array(inner_ix, dtype=ix.dtype)])
        all_iy = np.concatenate([iy, np.array(inner_iy, dtype=iy.dtype)])
        all_Ls = np.concatenate([Ls, np.full(n_eye_fill, 210.0, dtype=np.float32)])
        is_inner_eye = np.concatenate([
            np.zeros(n_mask, dtype=np.float32),
            np.ones(n_eye_fill, dtype=np.float32),
        ])
    else:
        all_ix, all_iy, all_Ls = ix, iy, Ls
        is_inner_eye = np.zeros(n_mask, dtype=np.float32)

    nx = (all_ix.astype(np.float32) - cx_img) / half_w
    ny = (all_iy.astype(np.float32) - cy_img) / half_h

    wx = nx * aspect * 1.05
    wy = ny * 1.05

    # 3D Head / Ellipsoid curvature: z = sqrt(max(0, 1 - x^2 - y^2))
    r2 = np.minimum(0.995, nx * nx * 0.90 + ny * ny * 0.66)
    wz = np.sqrt(np.maximum(0.0, 1.0 - r2)) * 0.58

    # Eye region detection (both bright eye bezels/rims + completely filled inner lens dots)
    in_eye_band = (np.abs(nx) >= 0.10) & (np.abs(nx) <= 0.80) & (ny >= -0.28) & (ny <= 0.38)
    is_eye_rim = np.where(in_eye_band & (all_Ls > 112.0) & (is_inner_eye < 0.5),
                          np.minimum(1.0, (all_Ls - 112.0) / 85.0), 0.0).astype(np.float32)
    is_eye = np.maximum(is_eye_rim, is_inner_eye).astype(np.float32)
    wz = np.where(is_inner_eye > 0.5, wz + 0.04, np.where(is_eye_rim > 0.0, wz + 0.03, wz))

    # Smooth chin alpha fade-out (Y-down: chin is ny > 0.38)
    chin_fade = np.ones_like(ny)
    chin_sel = (ny > 0.38) & (is_inner_eye < 0.5)
    t_chin = np.minimum(1.0, (ny[chin_sel] - 0.38) / 0.62)
    chin_fade[chin_sel] = np.power(np.maximum(0.0, 1.0 - t_chin), 1.45)

    lr = np.clip((nx + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    alpha = np.minimum(1.0, (0.56 + 0.44 * np.minimum(1.0, all_Ls / 160.0)) * chin_fade).astype(np.float32)
    lum_norm = np.clip(all_Ls / 235.0, 0.0, 1.0).astype(np.float32)
    seeds = (((np.arange(len(all_ix)) * 0.61803398875) % 1.0) * (math.pi * 2.0)).astype(np.float32)

    pts = np.stack([wx, wy, wz], axis=1).astype(np.float32)
    return pts, lum_norm, lr, is_eye, is_inner_eye, alpha, seeds


class SpidyHologramFace:
    """
    High-density, high-brightness 3D holographic Spider-Man mask sampled from ``assets/spidey_mask.jpg``
    with the inner layer of both eyes completely filled with glowing holographic dots.

    Drop-in replacement for :class:`DotBlob` (identical ``paint`` signature). Reacts across
    all assistant states (``idle``, ``listening``, ``thinking``, ``speaking``, ``working``, ``error``).
    """

    def __init__(self, dense: bool = True) -> None:
        sampled = _sample_spidey_mask_image(dense=dense)
        if sampled is not None:
            self.pts, self.lum, self.lr, self.is_eye, self.is_inner_eye, self.alpha, self.seed = sampled
        else:
            sphere = _fibonacci_sphere(1200 if dense else 300)
            self.pts = sphere.astype(np.float32)
            self.lum = np.full(len(sphere), 0.7, dtype=np.float32)
            self.lr = np.clip((sphere[:, 0] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
            self.is_eye = np.zeros(len(sphere), dtype=np.float32)
            self.is_inner_eye = np.zeros(len(sphere), dtype=np.float32)
            self.alpha = np.ones(len(sphere), dtype=np.float32)
            self.seed = np.zeros(len(sphere), dtype=np.float32)
        self.dense = dense

    def paint(self, p: QPainter, cx: float, cy: float, radius: float, phase: float, level: float,
              tilt: tuple[float, float] = (0.0, 0.0), state: str = "idle", k: float = 1.0,
              rings: bool = False, grid_rect: QRectF | None = None) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        r_head = radius * 1.03
        cy_adj = cy + radius * 0.04
        speech_wave = 0.5 + 0.5 * math.sin(phase * 3.4) * math.cos(phase * 1.9)
        energy = max(level, 0.32 + 0.46 * speech_wave) if state == "speaking" else level

        self._glow(p, cx, cy_adj, r_head, energy, state, tilt)
        self._dots(p, cx, cy_adj, r_head, phase, level, energy, tilt, state, k)
        p.restore()

    @staticmethod
    def _glow(p: QPainter, cx: float, cy: float, radius: float, energy: float, state: str,
              tilt: tuple[float, float]) -> None:
        if state == "error":
            c_outer, c_mid, c_eye = (0.07, 0.85, 0.95), (0.05, 0.90, 0.95), (0.10, 0.82, 1.0)
        else:
            c_outer, c_mid, c_eye = (0.74, 0.80, 0.95), (0.63, 0.78, 0.98), (0.56, 0.62, 1.0)

        p.setPen(Qt.PenStyle.NoPen)
        r_atmo = radius * 1.95
        g = QRadialGradient(QPointF(cx, cy - radius * 0.04), r_atmo)
        g.setColorAt(0.0, _hsv(*c_outer, 95 + 75 * energy))
        g.setColorAt(0.45, _hsv(*c_mid, 38 + 34 * energy))
        g.setColorAt(1.0, _hsv(*c_outer, 0))
        p.setBrush(QBrush(g))
        p.drawEllipse(QPointF(cx, cy - radius * 0.04), r_atmo, r_atmo)

        # Dual focused eye blooms (subtle enough so inner eye dots stay ultra-crisp)
        tx = math.sin(math.radians(tilt[0]) * 1.6) * radius * 0.06
        ty = math.sin(math.radians(tilt[1]) * 1.4) * radius * 0.04
        eye_r = radius * (0.68 + 0.20 * energy)
        for sign in (-1, 1):
            ex = cx + sign * radius * 0.43 + tx
            ey = cy + radius * 0.16 + ty
            col_e = (0.74, 0.68, 1.0) if (sign < 0 and state != "error") else c_eye
            eg = QRadialGradient(QPointF(ex, ey), eye_r)
            eg.setColorAt(0.0, _hsv(*col_e, 58 + 75 * energy))
            eg.setColorAt(0.45, _hsv(*c_mid, 24 + 32 * energy))
            eg.setColorAt(1.0, _hsv(*c_mid, 0))
            p.setBrush(QBrush(eg))
            p.drawEllipse(QPointF(ex, ey), eye_r, eye_r)

    def _dots(self, p: QPainter, cx: float, cy: float, radius: float, phase: float, level: float,
              energy: float, tilt: tuple[float, float], state: str, k: float) -> None:
        pts = self.pts.copy()
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        dist = np.hypot(x, y)

        if state in ("idle", "wake_ready"):
            breath = 1.0 + 0.024 * math.sin(phase * 1.4)
            x *= breath
            y *= breath
            z *= breath
            yaw = math.sin(phase * 0.75) * 0.13 + math.radians(tilt[0]) * 2.0
            pitch = 0.03 * math.cos(phase * 0.55) + math.radians(tilt[1]) * 1.8
            cy_bob = cy + math.sin(phase * 1.4) * radius * 0.025
        elif state == "listening":
            wave = 0.5 + 0.5 * np.sin(dist * 9.5 - phase * 4.5)
            amp = 0.025 + 0.10 * level
            inv_d = np.where(dist > 0.001, 1.0 / np.maximum(dist, 0.001), 0.0)
            x += x * inv_d * wave * amp * 0.45
            y += y * inv_d * wave * amp * 0.45
            z += wave * amp
            yaw = math.sin(phase * 0.5) * 0.06 + math.radians(tilt[0]) * 2.0
            pitch = -0.15 + math.radians(tilt[1]) * 1.8
            cy_bob = cy
        elif state in ("thinking", "working"):
            ang = phase * 2.2 + self.seed + dist * 3.0
            swirl = 0.026 * (0.5 + 0.5 * np.sin(phase * 1.8 + dist * 2.5))
            x += np.cos(ang) * swirl
            y += np.sin(ang * 1.15) * swirl * 0.85
            z += np.sin(phase * 3.0 + self.seed) * 0.03
            yaw = math.sin(phase * 1.1) * 0.17 + math.radians(tilt[0]) * 2.0
            pitch = math.radians(tilt[1]) * 1.8
            cy_bob = cy
        elif state == "speaking":
            pulse = 0.03 + 0.12 * energy
            wave = 0.65 + 0.35 * np.sin(dist * 6.0 - phase * 5.2)
            scale = 1.0 + pulse * 0.50 * wave
            x *= scale
            y *= scale
            z = z * scale + self.is_eye * (0.04 + 0.09 * energy)
            yaw = math.sin(phase * 1.9) * 0.08 + math.radians(tilt[0]) * 2.0
            pitch = 0.05 * energy + math.radians(tilt[1]) * 1.8
            cy_bob = cy + math.sin(phase * 2.6) * radius * 0.015
        else:  # error
            yaw = math.radians(tilt[0]) * 2.0
            pitch = 0.06 + math.radians(tilt[1]) * 1.8
            cy_bob = cy

        cyw, syw, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        x1 = x * cyw + z * syw
        z1 = -x * syw + z * cyw
        y2 = y * cp - z1 * sp
        z2 = y * sp + z1 * cp

        persp = 1.0 / (1.0 - 0.24 * z2)
        sx = cx + x1 * persp * radius
        sy = cy_bob + y2 * persp * radius

        size_scale = max(0.55, radius / 150.0)
        pen = QPen()
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)

        lr_bin = np.clip((self.lr * 4).astype(int), 0, 3)
        a_bin = np.clip((self.alpha * self.lum * 3.0).astype(int), 0, 2)
        eye_bin = np.where(self.is_inner_eye > 0.5, 2, (self.is_eye > 0.35).astype(int))
        is_err = state == "error"
        is_think = state in ("thinking", "working")
        think_shift = 0.5 + 0.5 * math.sin(phase * 3.2) if is_think else 0.0

        # Pass A: boosted luminous neon bloom halo around eyes & mask contours
        if self.dense and radius >= 50:
            for e_flag, w_mult, base_a in ((2, 5.2, 48 + 60 * energy), (1, 6.2, 68 + 70 * energy), (0, 4.2, 28 + 26 * energy)):
                sel = (eye_bin == e_flag) & (self.lum > (0.35 if e_flag else 0.45)) & (self.alpha > 0.22)
                if not sel.any():
                    continue
                for hb in range(4):
                    hsel = sel & (lr_bin == hb)
                    if not hsel.any():
                        continue
                    u = (hb + 0.5) / 4.0
                    if is_err:
                        hue, sat = 0.09, 0.85
                    else:
                        hue = 0.755 - 0.165 * u + (0.04 * (think_shift - 0.5) if is_think else 0.0)
                        sat = max(0.18, (0.68 - 0.14 * u) - (0.30 * energy if (e_flag and state == "speaking") else 0.0))
                    pen.setWidthF(w_mult * size_scale * k)
                    pen.setColor(_hsv(hue, sat, 1.0, min(255.0, base_a)))
                    p.setPen(pen)
                    p.drawPoints(QPolygonF([QPointF(px, py) for px, py in zip(sx[hsel].tolist(), sy[hsel].tolist())]))

        # Pass B: crisp high-brightness holographic dot cores (including filled inner eye lenses)
        for hb in range(4):
            u = (hb + 0.5) / 4.0
            h_sel = lr_bin == hb
            if not h_sel.any():
                continue
            for eb in (0, 1, 2):
                e_sel = h_sel & (eye_bin == eb)
                if not e_sel.any():
                    continue
                for ab in range(3):
                    sel = e_sel & (a_bin == ab)
                    if not sel.any():
                        continue
                    t_a = (ab + 0.5) / 3.0
                    if is_err:
                        hue = 0.08 + 0.03 * min(1, eb)
                        sat = 0.86 - 0.12 * min(1, eb)
                    else:
                        hue = 0.755 - 0.165 * u + (0.06 * (think_shift - 0.5) if is_think else 0.0)
                        if eb == 2:
                            # Inner eye holographic dot fill: bright ice-cyan / violet-white matrix
                            hue = 0.60 - 0.07 * u
                            sat = max(0.10, 0.34 - 0.10 * u - (0.18 * energy if state == "speaking" else 0.0))
                        elif eb == 1:
                            sat = max(0.08, 0.48 - 0.14 * u - (0.28 * energy if state == "speaking" else 0.0))
                        else:
                            sat = max(0.20, 0.70 - 0.14 * u - (0.12 * level if state == "listening" else 0.0))
                    alpha_val = (155 + 100 * t_a) if eb == 0 else (220 + 35 * t_a)
                    if eb == 2:
                        alpha_val = 235 + 20 * energy
                    if state == "speaking" and eb >= 1:
                        alpha_val = min(255.0, alpha_val * (1.15 + 0.30 * energy))
                    w = ((1.50 + 1.35 * t_a) if eb == 0 else ((1.85 + 0.35 * t_a) if eb == 2 else (2.30 + 0.90 * t_a))) * size_scale * k
                    if state == "speaking" and eb >= 1:
                        w *= (1.0 + 0.18 * energy)
                    if not self.dense:
                        w = max(1.15 * k, w * 1.45)
                    pen.setWidthF(w)
                    pen.setColor(_hsv(hue, max(0.05, sat), 1.0, min(255.0, alpha_val)))
                    p.setPen(pen)
                    p.drawPoints(QPolygonF([QPointF(px, py) for px, py in zip(sx[sel].tolist(), sy[sel].tolist())]))
