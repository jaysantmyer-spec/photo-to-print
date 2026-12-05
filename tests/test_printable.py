"""Tests for the no-GPU half (mesh loading, repair, export). Run: python -m pytest tests"""
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from photo2print.meshio import load_mesh, save_mesh  # noqa: E402
from photo2print.printable import PrintSettings, make_printable, mesh_report  # noqa: E402


def uv_sphere(n=48, r=1.0):
    th = np.linspace(0, np.pi, n); ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    T, P = np.meshgrid(th, ph, indexing="ij")
    V = np.stack([r * np.sin(T) * np.cos(P), r * np.cos(T), r * np.sin(T) * np.sin(P)], -1).reshape(-1, 3)
    F = []
    m = 2 * n
    for i in range(n - 1):
        for j in range(m):
            a, b = i * m + j, i * m + (j + 1) % m
            c, d = a + m, b + m
            F += [[a, c, b], [b, c, d]]
    return V, np.array(F)


def test_holey_sphere_becomes_solid(tmp_path):
    V, F = uv_sphere()
    F = F[np.arange(len(F)) % 97 != 0]            # punch holes like a bad AI mesh
    s = PrintSettings(height=30, base="round", socket=8, socket_depth=4, pitch=0.3)
    v, f = make_printable(V, F, s)
    rep = mesh_report(v, f)
    assert rep["watertight"]
    assert rep["size_mm"][2] > 30                # model + plinth
    assert abs(v[:, 2].min()) < 1e-6              # sits on the bed
    p = save_mesh(tmp_path / "s.3mf", v, f)
    assert "3D/3dmodel.model" in zipfile.ZipFile(p).namelist()


def test_round_trip_formats(tmp_path):
    V, F = uv_sphere(16)
    for ext in (".obj", ".stl"):
        p = save_mesh(tmp_path / f"m{ext}", V, F)
        v, f = load_mesh(p)
        assert len(f) == len(F)


def test_orientation_y_up_to_z_up():
    V, F = uv_sphere(24)
    V = V * [1, 2, 1]                              # tall along +Y
    v, f = make_printable(V, F, PrintSettings(height=40, cut=0, pitch=0.4))
    size = v.max(0) - v.min(0)
    assert size[2] > size[0] * 1.6                 # now tall along Z


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        test_holey_sphere_becomes_solid(Path(d)); test_round_trip_formats(Path(d))
    test_orientation_y_up_to_z_up()
    print("all tests passed")
