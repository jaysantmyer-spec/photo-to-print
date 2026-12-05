# One-time setup on a Windows PC with an NVIDIA graphics card (12 GB+ VRAM recommended).
# Needs: Python 3.10 (python.org), Git, and a current NVIDIA driver.
# Run from the repo folder in PowerShell:   powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

Write-Host "== Creating virtual environment (.venv)"
py -3.10 -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

Write-Host "== Installing PyTorch with CUDA 12.4"
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

Write-Host "== Getting Hunyuan3D-2.1"
if (-not (Test-Path third_party\Hunyuan3D-2.1)) {
    git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 third_party\Hunyuan3D-2.1
}

Write-Host "== Installing requirements"
pip install -r requirements-hunyuan-shape.txt
pip install -r requirements.txt

python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE FOUND - check your NVIDIA driver')"
Write-Host ""
Write-Host "Done. Start the app with:  .\.venv\Scripts\Activate.ps1 ; python app.py"
