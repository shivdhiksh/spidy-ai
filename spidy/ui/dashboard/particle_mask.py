"""The owner's holographic dot lenses, using the supplied artwork in red.

The neutral view uses the actual reference. Small interactive relief turns and
mechanical eyelids provide expressions without replacing its eye geometry.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QTransform

ART_W, ART_H = 840, 400
REFERENCE_ASSET = Path(__file__).with_name("holographic_eyes_reference.png")
# Remove only the black margins at draw time. The packaged PNG is unchanged.
REFERENCE_CROP = QRect(275, 65, 1050, 500)


@lru_cache(maxsize=1)
def _art() -> QPixmap:
    image = QImage(str(REFERENCE_ASSET))
    if image.isNull():
        raise RuntimeError(f"Missing holographic eye artwork: {REFERENCE_ASSET.name}")
    image = image.copy(REFERENCE_CROP).scaled(
        ART_W, ART_H, Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    ).convertToFormat(QImage.Format.Format_RGBA8888)
    pixels = np.frombuffer(image.bits(), np.uint8).reshape(ART_H, ART_W, 4)
    # Apply the requested red material at render time. Keep the provided
    # geometry, individual dots, glow falloff and bright white rim highlights.
    source = pixels[:, :, :3].astype(np.float32)
    energy = source.max(axis=2)
    white = source[:, :, 0]
    rgb = np.dstack((
        energy,
        np.minimum(energy, white * .88 + energy * .04),
        np.minimum(energy, white * .92 + energy * .08),
    )).astype(np.uint8)
    # Premultiplied emission removes only the black matte around the lenses.
    rgba = np.ascontiguousarray(np.dstack((rgb, rgb.max(axis=2))))
    emission = QImage(
        rgba.data, ART_W, ART_H, rgba.strides[0],
        QImage.Format.Format_RGBA8888_Premultiplied,
    ).copy()
    return QPixmap.fromImage(emission)


@lru_cache(maxsize=8)
def eye_anchors(count: int) -> tuple[tuple[float, float], ...]:
    """Particle destinations sampled from the very artwork used by the dashboard.

    Coordinates are relative to the hero centre in units of its paint radius.
    Sharing these destinations keeps the opening effect registered to both lenses.
    """
    image = _art().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    pixels = np.frombuffer(image.bits(), np.uint8).reshape(ART_H, ART_W, 4)
    ys, xs = np.nonzero((pixels[:, :, 0] > 150) & (pixels[:, :, 3] > 80))
    rng = np.random.default_rng(43)
    indices = rng.choice(len(xs), count, replace=count > len(xs))
    scale = 5.25 / ART_W
    return tuple(((float(xs[i])-ART_W/2)*scale, (float(ys[i])-ART_H/2)*scale) for i in indices)


# Matching upper and lower cubic curves, from the outer tip to inner corner.
# Coordinates register to the reference crop. The second lens is its mirror.
_LEFT = np.array([
    [(35.2, 24.8), (136.0, 102.0), (256.0, 193.0), (337.6, 256.8)],
    [(35.2, 24.8), (48.8, 283.2), (179.2, 469.6), (337.6, 256.8)],
], dtype=float)
_RIGHT = _LEFT.copy()
_RIGHT[:, :, 0] = ART_W - _RIGHT[:, :, 0]
_CONTOURS = (_LEFT, _RIGHT)


def _shutters(painter: QPainter, contours: np.ndarray, closure: float) -> None:
    if closure < .001:
        return
    top, bottom = contours
    for outer, opposite, share in ((top, bottom, .55), (bottom, top, .45)):
        edge = outer
        for leaf in range(3):
            progress = closure * share * (leaf + 1) / 3
            inner = outer + (opposite - outer) * progress
            blade = QPainterPath(QPointF(*edge[0]))
            blade.cubicTo(*edge[1:].ravel())
            blade.cubicTo(*inner[-2::-1].ravel())
            blade.closeSubpath()
            painter.fillPath(blade, QColor(8 + leaf, 0, 2 + leaf))
            seam = QPainterPath(QPointF(*inner[0]))
            seam.cubicTo(*inner[1:].ravel())
            painter.setPen(QPen(QColor(255, 46, 67, 100), .65))
            painter.drawPath(seam)
            edge = inner


@lru_cache(maxsize=1)
def _mesh():
    cols, rows = 16, 8
    x, y = np.meshgrid(
        np.linspace(-ART_W / 2, ART_W / 2, cols + 1),
        np.linspace(-ART_H / 2, ART_H / 2, rows + 1),
    )
    # Two gently curved lens surfaces; there is no spherical head or nose.
    z = 30 + 38 * np.exp(-((np.abs(x) - 200) / 175)**2 - ((y - 10) / 190)**2)
    tiles = []
    for row in range(rows):
        for col in range(cols):
            rect = QRectF(col * ART_W / cols, row * ART_H / rows, ART_W / cols, ART_H / rows)
            src = QPolygonF([rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft()])
            tiles.append((row, col, rect, src))
    return x, y, z, tiles


def _project(painter: QPainter, texture: QPixmap, yaw: float, pitch: float) -> None:
    if abs(yaw) < .0001 and abs(pitch) < .0001:
        painter.drawPixmap(QRectF(-ART_W / 2, -ART_H / 2, ART_W, ART_H), texture, QRectF(texture.rect()))
        return
    x, y, z, tiles = _mesh()
    focal = 1100.0
    base = (focal - z) / focal
    xx = x * base * math.cos(yaw) + (z - 35) * math.sin(yaw)
    zz = -x * base * math.sin(yaw) + (z - 35) * math.cos(yaw)
    yy = y * base * math.cos(pitch) - zz * math.sin(pitch)
    zz = y * base * math.sin(pitch) + zz * math.cos(pitch) + 35
    scale = focal / (focal - zz)
    points = [[QPointF(a, b) for a, b in zip(xs, ys)] for xs, ys in zip(xx * scale, yy * scale)]
    for row, col, rect, src in tiles:
        dst = QPolygonF([
            points[row][col], points[row][col + 1],
            points[row + 1][col + 1], points[row + 1][col],
        ])
        transform = QTransform()
        if QTransform.quadToQuad(src, dst, transform):
            painter.save()
            painter.setWorldTransform(transform, True)
            painter.drawPixmap(rect, texture, rect)
            painter.restore()


def _ease(elapsed: float, duration: float) -> float:
    t = min(1.0, max(0.0, elapsed / duration))
    return t*t*t*(10+t*(6*t-15))


def shutter_pose(state, level, elapsed, replay=False, origin=(0.0, 0.0)):
    if replay or state == "listening":
        close = _ease(elapsed, .12)
        release = _ease(elapsed - .20, .22)
        return tuple((value + (.78 - value)*close)*(1-release) for value in origin)
    target = (.45, .16) if state in ("thinking", "working") else (0.0, 0.0)
    if state == "speaking":
        target = (.025 + .13 * level,) * 2
    mix = _ease(elapsed, .20)
    return tuple(a+(b-a)*mix for a, b in zip(origin, target))


class ParticleMask:
    def paint(self, p, cx, cy, radius, phase, level, tilt=(0, 0), state="idle",
              k=1.0, rings=False, elapsed=1.0, replay=False, origin=(0.0, 0.0)):
        mini = radius < 40*k
        left, right = (0.0, 0.0) if mini else shutter_pose(state, level, elapsed, replay, origin)
        texture = _art()
        if max(left, right) > .001:
            texture = QPixmap(texture)
            q = QPainter(texture)
            q.setRenderHint(QPainter.RenderHint.Antialiasing)
            for contour, closure in zip(_CONTOURS, (left, right)):
                _shutters(q, contour, closure)
            q.end()
        p.save()
        p.translate(cx, cy)
        width = radius * (2.5 if mini else 5.25)
        p.scale(width / ART_W, width / ART_W)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        # Keep the neutral shape registered to the supplied image. Only small
        # cursor-led turns and listening nods move the reference relief.
        nod = 0.0
        if not mini and (replay or state == "listening"):
            nod = .8 * _ease(elapsed - .14, .2) * (1-_ease(elapsed - .5, .3))
        yaw = 0.0 if mini else math.radians(.30 * tilt[0])
        pitch = 0.0 if mini else math.radians(-.25 * tilt[1] + nod)
        _project(p, texture, yaw, pitch)
        p.restore()
