#!/usr/bin/env bash
# One-time setup on Linux with an NVIDIA GPU (12 GB+ VRAM recommended). Needs python3.10+, git.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
echo "== Creating virtual environment (.venv)"
$PY -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

echo "== Installing PyTorch with CUDA 12.4"
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

echo "== Getting Hunyuan3D-2.1"
[ -d third_party/Hunyuan3D-2.1 ] || git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 third_party/Hunyuan3D-2.1

echo "== Installing requirements"
pip install -r requirements-hunyuan-shape.txt
pip install -r requirements.txt

python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE FOUND')"
echo
echo "Done. Start the app with:  source .venv/bin/activate && python app.py"
