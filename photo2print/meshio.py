"""Read and write triangle meshes with nothing but numpy.

Supported input:  .obj  .stl (ascii + binary)  .glb / .gltf (embedded or side-car .bin)
Supported output: .3mf  .stl (binary)
"""
from __future__ import annotations

import base64
import json
import struct
import zipfile
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- input
def load_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (vertices float64 [n,3], faces int64 [m,3])."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".obj":
        return _load_obj(path)
    if ext == ".stl":
        return _load_stl(path)
    if ext in (".glb", ".gltf"):
        return _load_gltf(path)
    raise ValueError(f"Unsupported mesh format: {ext} (use .obj, .stl, .glb or .gltf)")


def _load_obj(path: Path):
    verts, faces = [], []
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                for k in range(1, len(idx) - 1):  # fan-triangulate polygons
                    faces.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(verts, float), np.asarray(faces, np.int64)


def _load_stl(path: Path):
    data = path.read_bytes()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):  # binary
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            tri = rec["v"].astype(float).reshape(-1, 3)
            return _weld(tri)
    pts = [list(map(float, ln.split()[1:4])) for ln in data.decode(errors="ignore").splitlines()
           if ln.strip().startswith("vertex")]
    return _weld(np.asarray(pts, float))


def _weld(tri_points: np.ndarray):
    v, inv = np.unique(tri_points.round(6), axis=0, return_inverse=True)
    return v, inv.reshape(-1, 3).astype(np.int64)


_GL_DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_GL_SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _load_gltf(path: Path):
    raw = path.read_bytes()
    bin_chunk = b""
    if raw[:4] == b"glTF":
        off = 12
        gltf = None
        while off < len(raw):
            length, ctype = struct.unpack("<I4s", raw[off:off + 8])
            chunk = raw[off + 8: off + 8 + length]
            if ctype == b"JSON":
                gltf = json.loads(chunk.decode())
            elif ctype.startswith(b"BIN"):
                bin_chunk = chunk
            off += 8 + length
    else:
        gltf = json.loads(raw.decode())

    buffers = []
    for b in gltf.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(bin_chunk)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buffers.append((path.parent / uri).read_bytes())

    def accessor(i):
        acc = gltf["accessors"][i]
        bv = gltf["bufferViews"][acc["bufferView"]]
        dt = np.dtype(_GL_DTYPES[acc["componentType"]])
        ncomp = _GL_SIZES[acc["type"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride", 0) or dt.itemsize * ncomp
        buf = buffers[bv["buffer"]]
        count = acc["count"]
        if stride == dt.itemsize * ncomp:
            arr = np.frombuffer(buf, dt, count * ncomp, start).reshape(count, ncomp)
        else:
            rows = [np.frombuffer(buf, dt, ncomp, start + k * stride) for k in range(count)]
            arr = np.vstack(rows)
        return arr

    def node_matrix(node):
        if "matrix" in node:
            return np.asarray(node["matrix"], float).reshape(4, 4).T
        m = np.eye(4)
        t = node.get("translation", [0, 0, 0]); r = node.get("rotation", [0, 0, 0, 1]); s = node.get("scale", [1, 1, 1])
        x, y, z, w = r
        rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        m[:3, :3] = rot * np.asarray(s, float)
        m[:3, 3] = t
        return m

    all_v, all_f, base = [], [], 0

    def add_mesh(mi, mat):
        nonlocal base
        for prim in gltf["meshes"][mi]["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            v = accessor(prim["attributes"]["POSITION"]).astype(float)
            v = v @ mat[:3, :3].T + mat[:3, 3]
            if "indices" in prim:
                f = accessor(prim["indices"]).reshape(-1, 3).astype(np.int64)
            else:
                f = np.arange(len(v)).reshape(-1, 3)
            all_v.append(v); all_f.append(f + base); base += len(v)

    def walk(ni, parent):
        node = gltf["nodes"][ni]
        mat = parent @ node_matrix(node)
        if "mesh" in node:
            add_mesh(node["mesh"], mat)
        for c in node.get("children", []):
            walk(c, mat)

    scenes = gltf.get("scenes")
    if scenes:
        for ni in scenes[gltf.get("scene", 0)]["nodes"]:
            walk(ni, np.eye(4))
    else:
        for mi in range(len(gltf.get("meshes", []))):
            add_mesh(mi, np.eye(4))
    if not all_v:
        raise ValueError("No triangle meshes found in glTF file")
    return np.vstack(all_v), np.vstack(all_f)


# --------------------------------------------------------------------------- output
def save_mesh(path: str | Path, V: np.ndarray, F: np.ndarray, name: str = "model") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == ".stl":
        _save_stl(path, V, F)
    elif ext == ".3mf":
        _save_3mf(path, V, F, name)
    elif ext == ".obj":
        with open(path, "w") as fh:
            fh.writelines(f"v {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in V)
            fh.writelines(f"f {p + 1} {q + 1} {r + 1}\n" for p, q, r in F)
    else:
        raise ValueError(f"Unsupported output format: {ext}")
    return path


def _save_stl(path: Path, V, F):
    tri = V[F].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    rec = np.zeros(len(F), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"] = n; rec["v"] = tri
    with open(path, "wb") as fh:
        fh.write(b"photo-to-print".ljust(80, b" "))
        fh.write(struct.pack("<I", len(F)))
        fh.write(rec.tobytes())


def _save_3mf(path: Path, V, F, name):
    vx = "".join(f'<vertex x="{a:.3f}" y="{b:.3f}" z="{c:.3f}"/>' for a, b, c in V)
    tx = "".join(f'<triangle v1="{p}" v2="{q}" v3="{r}"/>' for p, q, r in F)
    model = ('<?xml version="1.0" encoding="UTF-8"?>'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>'
             f'<object id="1" name="{name}" type="model"><mesh><vertices>{vx}</vertices>'
             f'<triangles>{tx}</triangles></mesh></object></resources>'
             '<build><item objectid="1"/></build></model>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
                   'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", model)
