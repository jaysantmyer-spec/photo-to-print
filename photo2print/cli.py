"""Command line: photo -> printable 3MF.

  python -m photo2print make  photo.jpg            # photo -> 3D bust (needs NVIDIA GPU + Hunyuan3D)
  python -m photo2print fix   model.glb            # any mesh (e.g. from an online demo) -> printable
  python -m photo2print prep  photo.jpg            # just cut out the background
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PRESETS = {
    "bust": dict(height=80, base="round", socket=0.0),
    "robot-head": dict(height=50, base="none", socket=12.9),
    "plain": dict(height=80, base="none", socket=0.0),
}


def _add_print_args(p):
    p.add_argument("-o", "--out", default="output", help="output folder (default: output)")
    p.add_argument("--name", help="base name for output files (default: input file name)")
    p.add_argument("--preset", choices=PRESETS, default="bust",
                   help="bust = 80 mm on a round plinth; robot-head = 50 mm with a 12.9 mm neck socket")
    p.add_argument("--height", type=float, help="model height in mm (plinth not included)")
    p.add_argument("--base", choices=["none", "round", "square"], help="add a plinth")
    p.add_argument("--socket", type=float, help="square socket width in mm, 0 for none")
    p.add_argument("--socket-depth", type=float, default=7.6)
    p.add_argument("--cut", type=float, default=0.03, help="flat-bottom cut: fraction (<1) or mm (>=1)")
    p.add_argument("--up", default="+y", help="up axis of the input mesh (default +y)")
    p.add_argument("--front", default="+z", help="axis the face points along in the input mesh (default +z)")
    p.add_argument("--detail", type=float, default=0.25, help="voxel size in mm; smaller = finer (default 0.25)")
    p.add_argument("--stl", action="store_true", help="also write an .stl")


def _settings(a):
    from .printable import PrintSettings
    pre = PRESETS[a.preset]
    return PrintSettings(
        height=a.height or pre["height"],
        base=a.base or pre["base"],
        socket=pre["socket"] if a.socket is None else a.socket,
        socket_depth=a.socket_depth, cut=a.cut, up=a.up, front=a.front, pitch=a.detail)


def _finish(V, F, a, name):
    from .meshio import save_mesh
    from .preview import save_preview
    from .printable import make_printable, mesh_report
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s = _settings(a)
    t = time.time()
    v, f = make_printable(V, F, s)
    for line in s.log:
        print("  -", line)
    files = [save_mesh(out / f"{name}.3mf", v, f, name)]
    if a.stl:
        files.append(save_mesh(out / f"{name}.stl", v, f))
    files.append(save_preview(out / f"{name}_preview.png", v, f))
    rep = mesh_report(v, f)
    print(f"  made printable in {time.time() - t:.1f}s: {json.dumps(rep)}")
    for p in files:
        print("  wrote", p)
    return files, rep


def main(argv=None):
    ap = argparse.ArgumentParser(prog="photo2print", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("make", help="photo -> printable bust (runs Hunyuan3D on your GPU)")
    m.add_argument("photo")
    m.add_argument("--steps", type=int, help="diffusion steps (more = slower, sometimes better)")
    m.add_argument("--seed", type=int, default=1234)
    m.add_argument("--octree-resolution", type=int, help="mesh resolution inside Hunyuan (e.g. 256-512)")
    m.add_argument("--low-vram", action="store_true", help="offload to CPU to fit smaller GPUs (slower)")
    m.add_argument("--hunyuan-dir", help="path to your Hunyuan3D-2.1 clone")
    _add_print_args(m)

    fx = sub.add_parser("fix", help="any mesh (.glb .obj .stl) -> printable")
    fx.add_argument("mesh")
    _add_print_args(fx)

    pr = sub.add_parser("prep", help="cut the person out of a photo")
    pr.add_argument("photo")
    pr.add_argument("-o", "--out", default="output")

    a = ap.parse_args(argv)

    if a.cmd == "prep":
        from .prep import prepare_photo
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        dst = out / (Path(a.photo).stem + "_cutout.png")
        prepare_photo(a.photo, dst)
        print("wrote", dst)
        return 0

    if a.cmd == "fix":
        from .meshio import load_mesh
        name = a.name or Path(a.mesh).stem + "_print"
        print(f"Loading {a.mesh}")
        V, F = load_mesh(a.mesh)
        print(f"  {len(V)} vertices, {len(F)} triangles")
        _finish(V, F, a, name)
        return 0

    if a.cmd == "make":
        from .generate import generate_shape
        from .meshio import save_mesh
        from .prep import prepare_photo
        name = a.name or Path(a.photo).stem
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        print("1/3 Cutting out the background")
        img = prepare_photo(a.photo, out / f"{name}_cutout.png")
        print("2/3 Generating the 3D shape (first run downloads the model, can take a while)")
        t = time.time()
        V, F = generate_shape(img, steps=a.steps, seed=a.seed, octree_resolution=a.octree_resolution,
                              path=a.hunyuan_dir, low_vram=a.low_vram)
        print(f"  done in {time.time() - t:.0f}s, {len(F)} triangles")
        save_mesh(out / f"{name}_raw.obj", V, F)
        print("3/3 Making it printable")
        _finish(V, F, a, name)
        return 0


if __name__ == "__main__":
    sys.exit(main())
