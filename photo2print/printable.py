"""Turn any (possibly messy) triangle mesh into a solid, watertight, print-ready model.

The mesh is voxelised, holes are closed, it is made solid, cut flat on the bottom,
optionally given a plinth and a socket, then re-meshed with marching cubes.
Because the output comes from a voxel grid it is always watertight and manifold.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes

AXES = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}


def _axis(spec: str) -> np.ndarray:
    spec = spec.strip().lower()
    sign = -1.0 if spec.startswith("-") else 1.0
    return sign * np.asarray(AXES[spec.lstrip("+-")], float)


@dataclass
class PrintSettings:
    height: float = 80.0          # final height of the model itself, mm (plinth not included)
    up: str = "+y"                # which axis is "up" in the input mesh
    front: str = "+z"             # which axis the face looks along in the input mesh
    pitch: float = 0.25           # voxel size, mm (smaller = more detail, more memory)
    cut: float = 0.03             # flat-bottom cut: fraction of height (<1) or mm (>=1)
    base: str = "none"            # none | round | square
    base_height: float = 5.0
    base_margin: float = 3.0
    socket: float = 0.0           # square socket width in mm (0 = none), e.g. 12.9 for the robot neck
    socket_depth: float = 7.6
    close: int = 1                # hole closing strength (voxels); raised automatically if needed
    smooth: float = 0.6           # surface smoothing (voxels)
    max_voxels: float = 60e6      # memory guard; pitch is raised if the grid would be bigger
    log: list = field(default_factory=list)


def orient(V: np.ndarray, up: str, front: str) -> np.ndarray:
    """Rotate so `up` -> +Z and `front` -> -Y (the face looks at you in Bambu Studio's front view)."""
    u, f = _axis(up), _axis(front)
    if abs(np.dot(u, f)) > 1e-6:
        raise ValueError("up and front must be different axes")
    S = np.column_stack([np.cross(-f, u), -f, u])
    return V @ S  # == (S.T @ V.T).T


def _rasterize_surface(V, F, origin, pitch, shape):
    grid = np.zeros(shape, bool)
    tri = V[F]
    edges = np.stack([tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 2]], 1)
    k = np.ceil(np.linalg.norm(edges, axis=2).max(1) / (0.5 * pitch)).astype(int)
    k = np.clip(k, 1, 256)
    for kk in np.unique(k):
        sel = tri[k == kk]
        a, b = np.meshgrid(np.arange(kk + 1), np.arange(kk + 1), indexing="ij")
        m = a + b <= kk
        bary = np.stack([a[m], b[m], kk - a[m] - b[m]], 1) / kk          # (s,3)
        for start in range(0, len(sel), max(1, 2_000_000 // len(bary))):
            chunk = sel[start:start + max(1, 2_000_000 // len(bary))]
            pts = np.einsum("sk,tkd->tsd", bary, chunk).reshape(-1, 3)
            idx = np.floor((pts - origin) / pitch).astype(int)
            np.clip(idx, 0, np.array(shape) - 1, out=idx)
            grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return grid


def make_printable(V: np.ndarray, F: np.ndarray, s: PrintSettings | None = None):
    """Return (vertices, faces) of a watertight, print-ready mesh in millimetres, Z up, face toward -Y."""
    s = s or PrintSettings()
    log = s.log
    V = orient(np.asarray(V, float), s.up, s.front)

    cut_frac = s.cut if s.cut < 1 else 0.0
    raw_h = V[:, 2].max() - V[:, 2].min()
    target = s.height / (1 - cut_frac) if cut_frac else s.height + s.cut
    V = (V - V.min(0)) * (target / raw_h)
    cut_mm = cut_frac * target if cut_frac else s.cut

    ext = V.max(0)
    pitch = max(s.pitch, (np.prod(ext + 4 * s.pitch) / s.max_voxels) ** (1 / 3))
    if pitch > s.pitch + 1e-9:
        log.append(f"voxel size raised to {pitch:.3f} mm to stay within memory limit")
    pad = 3
    origin = -pad * pitch
    shape = tuple(np.ceil((ext + 2 * pad * pitch) / pitch).astype(int) + 1)
    shell = _rasterize_surface(V, F, origin, pitch, shape)

    # close holes, make solid
    for close in range(s.close, s.close + 4):
        st = ndimage.generate_binary_structure(3, 1)
        g = ndimage.binary_dilation(shell, st, iterations=close) if close else shell
        solid = ndimage.binary_fill_holes(g)
        if close:
            solid = ndimage.binary_erosion(solid, st, iterations=close) | shell
        if solid.sum() > 1.6 * shell.sum():
            break
        log.append(f"mesh has holes; retrying with stronger hole closing ({close + 1})")
    else:
        log.append("warning: could not make the model solid; output may be a thin shell")

    lab, n = ndimage.label(solid)
    if n > 1:
        sizes = ndimage.sum(solid, lab, range(1, n + 1))
        solid = lab == (1 + int(np.argmax(sizes)))
        log.append(f"removed {n - 1} loose piece(s)")

    zs = np.nonzero(solid.any((0, 1)))[0]
    k_cut = zs[0] + int(round(cut_mm / pitch))
    solid[:, :, :k_cut] = False
    bottom = solid[:, :, k_cut]
    if not bottom.any():
        raise ValueError("cut removed the whole model; use a smaller --cut")
    bx, by = np.nonzero(bottom)
    cx, cy = (bx.min() + bx.max()) / 2, (by.min() + by.max()) / 2

    if s.base != "none":
        bh = int(round(s.base_height / pitch)); mg = s.base_margin / pitch
        if s.base == "round":
            r = np.sqrt((bx - cx) ** 2 + (by - cy) ** 2).max() + mg
            half = np.array([r, r])
        else:
            half = np.array([(bx.max() - bx.min()) / 2 + mg, (by.max() - by.min()) / 2 + mg])
        need = int(np.ceil(max(half[0] - cx, half[0] + cx - shape[0], half[1] - cy, half[1] + cy - shape[1], 0))) + pad
        solid = np.pad(solid, ((need, need), (need, need), (0, 0)))
        cx += need; cy += need
        base_top = k_cut
        base_bot = base_top - bh
        if base_bot < pad:
            solid = np.pad(solid, ((0, 0), (0, 0), (pad - base_bot, 0)))
            shift = pad - base_bot; base_top += shift; base_bot += shift; k_cut += shift
        X, Y = np.meshgrid(np.arange(solid.shape[0]), np.arange(solid.shape[1]), indexing="ij")
        if s.base == "round":
            foot = (X - cx) ** 2 + (Y - cy) ** 2 <= half[0] ** 2
        else:
            foot = (np.abs(X - cx) <= half[0]) & (np.abs(Y - cy) <= half[1])
        solid[:, :, base_bot:base_top + 1] |= foot[:, :, None]
        k_bottom = base_bot
        log.append(f"added {s.base} plinth, {s.base_height:g} mm tall")
    else:
        k_bottom = k_cut

    if s.socket > 0:
        hw = s.socket / 2 / pitch
        d = int(round(s.socket_depth / pitch))
        X, Y = np.meshgrid(np.arange(solid.shape[0]), np.arange(solid.shape[1]), indexing="ij")
        hole = (np.abs(X + 0.5 - cx) <= hw) & (np.abs(Y + 0.5 - cy) <= hw)
        solid[:, :, k_bottom:k_bottom + d] &= ~hole[:, :, None]
        log.append(f"cut {s.socket:g} mm square socket, {s.socket_depth:g} mm deep")

    field_ = solid.astype(np.float32)
    if s.smooth > 0:
        field_ = ndimage.gaussian_filter(field_, s.smooth)
    field_ = np.pad(field_, 2)
    v, f, _, _ = marching_cubes(field_, 0.5, spacing=(pitch, pitch, pitch))
    tri = v[f]
    vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    if vol < 0:
        f = f[:, ::-1]
    v[:, 2] -= v[:, 2].min()
    v[:, 0] -= (v[:, 0].min() + v[:, 0].max()) / 2
    v[:, 1] -= (v[:, 1].min() + v[:, 1].max()) / 2
    return v, f.astype(np.int64)


def mesh_report(V, F) -> dict:
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    tri = V[F]
    vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    size = V.max(0) - V.min(0)
    return {"triangles": int(len(F)), "watertight": bool((cnt == 2).all()),
            "volume_cm3": round(abs(vol) / 1000, 1), "size_mm": [round(float(x), 1) for x in size],
            "pla_grams_solid": round(abs(vol) / 1000 * 1.24, 1)}
