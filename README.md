# Photo to Print

Turn a photo of a person into a 3D-printable bust, ready to open in Bambu Studio.

```
photo ──► cut out background ──► Hunyuan3D-2.1 (AI shape) ──► repair, flat base, plinth/socket ──► .3mf
```

- **AI shape:** [Tencent Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1), an open-source image-to-3D model.
- **Print prep (this repo):** makes any mesh solid and watertight, removes loose bits, scales it to millimetres, stands it upright facing front, cuts a flat bottom, and can add a round or square plinth and a square socket (for example, to sit on the robot body). The output is always manifold, so it slices cleanly.

![example](examples/robot_head_preview.png)

## Three ways to run it

| | Needs | Good for |
|---|---|---|
| **Google Colab** | A Google account | No gaming PC. Free GPU in the browser. |
| **Your PC** | NVIDIA GPU, 12 GB+ VRAM | Fast, private, unlimited |
| **Fix mode** | Any computer | Repairing a model you made in an online demo |

### 1. Google Colab (no GPU needed)

Open `notebooks/Photo_to_Print_Colab.ipynb` in Colab (on GitHub, open the file, then use **Open in Colab**, or upload it at colab.research.google.com). Set **Runtime → Change runtime type → T4 GPU**, then run the cells in order. The last cell prints a link to the web app.

### 2. Your own PC (NVIDIA)

Hunyuan3D's shape model needs about 10 GB of GPU memory. Install Python 3.10, Git and a current NVIDIA driver, then:

**Windows (PowerShell)**
```powershell
git clone https://github.com/jaysantmyer-spec/photo-to-print
cd photo-to-print
powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
.\.venv\Scripts\Activate.ps1
python app.py          # open http://127.0.0.1:7860
```

**Linux**
```bash
git clone https://github.com/jaysantmyer-spec/photo-to-print && cd photo-to-print
bash scripts/install_linux.sh
source .venv/bin/activate && python app.py
```

The first generation downloads the model weights from Hugging Face (several GB).

### 3. Fix mode (any computer, no GPU)

Made a model with the free [Hunyuan3D online demo](https://3d.hunyuan.tencent.com/), MakerLab, Meshy or Tripo? Make it print-ready:

```bash
pip install -r requirements.txt
python -m photo2print fix model.glb --preset bust
```

## Command line

```bash
python -m photo2print make photo.jpg                          # 80 mm bust on a round plinth
python -m photo2print make photo.jpg --preset robot-head      # 50 mm head with a 12.9 mm neck socket
python -m photo2print make photo.jpg --height 120 --base square --stl
python -m photo2print fix  model.glb --up +y --front +z       # repair any .glb/.obj/.stl
python -m photo2print prep photo.jpg                          # just cut out the background
```

Outputs go to `output/`: `NAME.3mf` (open this in Bambu Studio), `NAME_preview.png`, `NAME_raw.obj` (the unrepaired AI mesh) and `NAME_cutout.png`.

| Option | Default | What it does |
|---|---|---|
| `--preset` | `bust` | `bust`, `robot-head` or `plain` |
| `--height` | 80 | Model height in mm, not counting the plinth |
| `--base` | round | `round`, `square` or `none` |
| `--socket` | 0 | Square socket width in mm (12.9 fits the robot neck) |
| `--cut` | 0.03 | How much to slice off the bottom for a flat base: a fraction, or mm if 1 or more |
| `--detail` | 0.25 | Voxel size in mm. Smaller is finer but slower and needs more memory. |
| `--up` / `--front` | +y / +z | Axes of the input mesh, if the result comes out lying down or facing backwards |
| `--seed` | 1234 | Change it to get a different AI result from the same photo |
| `--low-vram` | off | Offloads to the CPU to fit smaller GPUs (slower) |

## Printing tips (Bambu A1)

- 0.12–0.16 mm layers for faces, 2–3 walls, 10–15% infill.
- Turn on **tree supports (auto)**, since chins, noses, ears and glasses overhang.
- The best photo for this is front-facing, evenly lit, with the whole head in frame and nothing covering the face.

## Troubleshooting

- **`ModuleNotFoundError` when generating:** run `pip install <the missing module>`. Hunyuan's full list is in `third_party/Hunyuan3D-2.1/requirements.txt`. Ours (`requirements-hunyuan-shape.txt`) leaves out the texture, Blender and deepspeed parts so it installs on Windows.
- **CUDA out of memory:** add `--low-vram`, close other GPU apps, or use Colab.
- **Model lying down or facing away:** in fix mode, try `--up +z` or `--front -z`.
- **Bumpy or blocky surface:** use `--detail 0.18`.

## Licenses

The code in this repo is MIT licensed. Hunyuan3D-2.1 is **not** included. It's downloaded by the install scripts and governed by the [Tencent Hunyuan 3D 2.1 Community License](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE). That license doesn't cover the EU, the UK or South Korea, and it requires AI-generated content to be labeled as such when shared publicly.

## Tests

```bash
python -m pytest tests     # mesh repair and export; no GPU needed
```
