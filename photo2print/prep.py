"""Photo preparation: cut the person out of the background and frame them for the 3D model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def remove_background(img: Image.Image) -> Image.Image:
    """Return an RGBA image with the background made transparent.

    Uses `rembg` if installed (it ships with Hunyuan3D's requirements). If the image
    already has transparency it is used as-is.
    """
    img = ImageOps.exif_transpose(img)
    if img.mode == "RGBA" and np.asarray(img)[..., 3].min() < 250:
        return img
    try:
        from rembg import remove
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Background removal needs the 'rembg' package: pip install rembg  "
                           "(or pass a photo that already has a transparent background)") from e
    return remove(img.convert("RGB"))


def frame_subject(img: Image.Image, margin: float = 0.12, size: int = 1024) -> Image.Image:
    """Crop to the visible subject and pad to a centred square, as the 3D model expects."""
    rgba = img.convert("RGBA")
    a = np.asarray(rgba)[..., 3]
    ys, xs = np.nonzero(a > 16)
    if len(xs) == 0:
        raise ValueError("No subject found in the photo")
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    sub = rgba.crop(box)
    side = int(max(sub.size) * (1 + 2 * margin))
    canvas = Image.new("RGBA", (side, side), (255, 255, 255, 0))
    canvas.paste(sub, ((side - sub.width) // 2, (side - sub.height) // 2), sub)
    return canvas.resize((size, size), Image.LANCZOS)


def prepare_photo(path_or_img, out_path: str | Path | None = None) -> Image.Image:
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    framed = frame_subject(remove_background(img))
    if out_path:
        framed.save(out_path)
    return framed
