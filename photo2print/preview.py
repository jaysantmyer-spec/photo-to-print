"""Quick shaded preview renders (front and three-quarter view) without OpenGL."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def render(V, F, yaw=0.0, size=600, color=(0.78, 0.78, 0.82)):
    a = np.radians(yaw)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    c = (V.max(0) + V.min(0)) / 2
    P = (V - c) @ R.T
    span = max(np.ptp(P[:, 0]), np.ptp(P[:, 2])) * 1.08
    px = span / size
    tri = P[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    L = np.array([-0.45, -0.75, 0.5]); L /= np.linalg.norm(L)
    shade = np.clip(n @ L, 0, 1) * 0.7 + 0.3
    zb = np.full((size, size), np.inf)
    img = np.ones((size, size, 3))
    cen = tri.mean(1)
    samples = [cen] + [0.5 * (tri[:, i] + cen) for i in range(3)] + [tri[:, i] for i in range(3)]
    front = n[:, 1] < 0.1
    for p in samples:
        u = ((p[:, 0] + span / 2) / px).astype(int)
        v = ((span / 2 - p[:, 2]) / px).astype(int)
        m = front & (u >= 0) & (u < size) & (v >= 0) & (v < size)
        uu, vv, dd, ss = u[m], v[m], p[m, 1], shade[m]
        o = np.argsort(-dd)
        uu, vv, dd, ss = uu[o], vv[o], dd[o], ss[o]
        upd = dd < zb[vv, uu]
        zb[vv[upd], uu[upd]] = dd[upd]
        img[vv[upd], uu[upd]] = np.outer(ss[upd], color)
    im = Image.fromarray((img * 255).astype(np.uint8))
    return im.filter(ImageFilter.MedianFilter(3))


def save_preview(path: str | Path, V, F, size=600) -> Path:
    views = [render(V, F, y, size) for y in (0, -35, -90)]
    sheet = Image.new("RGB", (size * len(views), size), "white")
    for i, im in enumerate(views):
        sheet.paste(im, (i * size, 0))
    path = Path(path)
    sheet.save(path)
    return path
