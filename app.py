"""Simple web app: upload a photo, get a printable 3MF.

    python app.py            # then open http://127.0.0.1:7860
    python app.py --share    # public link (used by the Colab notebook)
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import gradio as gr

from photo2print.meshio import load_mesh, save_mesh
from photo2print.preview import save_preview
from photo2print.printable import PrintSettings, make_printable, mesh_report

OUT = Path(tempfile.gettempdir()) / "photo2print"
OUT.mkdir(exist_ok=True)


def _settings(height, base, robot_socket, detail, up, front):
    return PrintSettings(height=height, base=base, socket=12.9 if robot_socket else 0.0,
                         pitch=detail, up=up, front=front)


def _export(V, F, s, stem):
    v, f = make_printable(V, F, s)
    tag = f"{stem}_{int(time.time())}"
    p3mf = save_mesh(OUT / f"{tag}.3mf", v, f, stem)
    pstl = save_mesh(OUT / f"{tag}.stl", v, f)
    prev = save_preview(OUT / f"{tag}_preview.png", v, f)
    rep = mesh_report(v, f)
    notes = "\n".join(f"- {x}" for x in s.log)
    info = (f"**Size:** {rep['size_mm'][0]} × {rep['size_mm'][1]} × {rep['size_mm'][2]} mm  \n"
            f"**Watertight:** {'yes' if rep['watertight'] else 'NO'}  \n"
            f"**PLA if printed solid:** ~{rep['pla_grams_solid']} g (much less with normal infill)\n\n{notes}")
    return str(pstl), str(prev), [str(p3mf), str(pstl)], info


def from_photo(photo, height, base, robot_socket, detail, steps, seed, progress=gr.Progress()):
    if photo is None:
        raise gr.Error("Upload a photo first")
    from photo2print.generate import generate_shape
    from photo2print.prep import prepare_photo
    progress(0.05, desc="Cutting out the background")
    img = prepare_photo(photo)
    progress(0.2, desc="Generating 3D shape (first run downloads the model)")
    V, F = generate_shape(img, steps=int(steps) or None, seed=int(seed))
    progress(0.8, desc="Making it printable")
    return (img,) + _export(V, F, _settings(height, base, robot_socket, detail, "+y", "+z"), "bust")


def from_mesh(mesh_file, height, base, robot_socket, detail, up, front):
    if mesh_file is None:
        raise gr.Error("Upload a .glb, .obj or .stl first")
    V, F = load_mesh(mesh_file)
    return _export(V, F, _settings(height, base, robot_socket, detail, up, front), Path(mesh_file).stem)


def build():
    with gr.Blocks(title="Photo to Print") as demo:
        gr.Markdown("# Photo to Print\nTurn a photo into a 3D-printable bust for your Bambu printer.")
        with gr.Row():
            height = gr.Slider(30, 200, value=80, step=5, label="Height (mm, without plinth)")
            base = gr.Dropdown(["round", "square", "none"], value="round", label="Plinth")
            robot = gr.Checkbox(False, label="Robot-neck socket (12.9 mm)")
            detail = gr.Slider(0.15, 0.6, value=0.25, step=0.05, label="Voxel size mm (smaller = finer, slower)")
        with gr.Tab("From a photo (needs GPU)"):
            with gr.Row():
                photo = gr.Image(type="pil", label="Photo")
                cut = gr.Image(type="pil", label="Cut-out sent to the model")
            with gr.Accordion("Advanced", open=False):
                steps = gr.Number(0, label="Diffusion steps (0 = model default)")
                seed = gr.Number(1234, label="Seed (change it for a different result)")
            go = gr.Button("Make my 3D print", variant="primary")
            view = gr.Model3D(label="3D preview")
            prev = gr.Image(label="Preview")
            files = gr.File(label="Download (open the .3mf in Bambu Studio)", file_count="multiple")
            info = gr.Markdown()
            go.click(from_photo, [photo, height, base, robot, detail, steps, seed], [cut, view, prev, files, info])
        with gr.Tab("Fix a mesh (no GPU needed)"):
            gr.Markdown("Got a model from an online demo? Upload it here to make it solid and printable.")
            mesh = gr.File(label=".glb / .obj / .stl", file_types=[".glb", ".gltf", ".obj", ".stl"], type="filepath")
            with gr.Row():
                up = gr.Dropdown(["+y", "+z", "-y", "-z", "+x", "-x"], value="+y", label="Up axis in file")
                front = gr.Dropdown(["+z", "-z", "+y", "-y", "+x", "-x"], value="+z", label="Face points along")
            go2 = gr.Button("Make printable", variant="primary")
            view2 = gr.Model3D(label="3D preview"); prev2 = gr.Image(label="Preview")
            files2 = gr.File(label="Download", file_count="multiple"); info2 = gr.Markdown()
            go2.click(from_mesh, [mesh, height, base, robot, detail, up, front], [view2, prev2, files2, info2])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build().queue().launch(share=a.share, server_port=a.port)
