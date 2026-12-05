"""Thin wrapper around Tencent's Hunyuan3D-2.1 shape model (image -> 3D mesh).

Hunyuan3D-2.1 is NOT bundled here. The install scripts clone it into
third_party/Hunyuan3D-2.1, or point HUNYUAN3D_DIR at your own copy.
It is licensed separately under the Tencent Hunyuan 3D 2.1 Community License.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = REPO_ROOT / "third_party" / "Hunyuan3D-2.1"
MODEL_ID = "tencent/Hunyuan3D-2.1"

_pipeline = None


def hunyuan_dir(path: str | os.PathLike | None = None) -> Path:
    d = Path(path or os.environ.get("HUNYUAN3D_DIR") or DEFAULT_DIR)
    if not (d / "hy3dshape").is_dir():
        raise FileNotFoundError(
            f"Hunyuan3D-2.1 not found at {d}. Run the install script, or set HUNYUAN3D_DIR "
            "to the folder you cloned https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 into.")
    return d


def load_pipeline(path=None, low_vram: bool = False):
    """Load the shape pipeline once (downloads ~several GB of weights on first run)."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    d = hunyuan_dir(path)
    for p in (d / "hy3dshape", d):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline  # noqa: E402

    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(MODEL_ID)
    if low_vram and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    _pipeline = pipe
    return pipe


def generate_shape(image, steps: int | None = None, seed: int | None = None,
                   octree_resolution: int | None = None, path=None, low_vram=False):
    """Run the model on a prepared RGBA PIL image. Returns (vertices, faces) as numpy arrays."""
    pipe = load_pipeline(path, low_vram)
    kwargs = {}
    if steps:
        kwargs["num_inference_steps"] = steps
    if octree_resolution:
        kwargs["octree_resolution"] = octree_resolution
    if seed is not None:
        import torch
        kwargs["generator"] = torch.manual_seed(seed)
    try:
        out = pipe(image=image, **kwargs)
    except TypeError:  # older/newer pipeline without these options
        out = pipe(image=image)
    mesh = out[0] if isinstance(out, (list, tuple)) else out
    if isinstance(mesh, (list, tuple)):
        mesh = mesh[0]
    return np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
