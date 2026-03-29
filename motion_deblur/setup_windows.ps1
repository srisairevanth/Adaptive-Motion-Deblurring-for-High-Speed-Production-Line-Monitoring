#!/usr/bin/env pwsh
<#
.SYNOPSIS
    One-click Windows setup for Adaptive Motion Deblurring project.
    Run from inside the motion_deblur folder.

.HOW TO RUN
    Right-click PowerShell → "Run as Administrator"  (or normal user is fine)
    Then:
        cd C:\Users\sai\OneDrive\Desktop\motion_deblur_complete\motion_deblur
        .\setup_windows.ps1
#>

Write-Host ""
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Adaptive Motion Deblurring — Windows Setup" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ""

# ── 1. Check Python ───────────────────────────────────────────
Write-Host "[1/7] Checking Python..." -ForegroundColor Yellow
try {
    $pyver = python --version 2>&1
    Write-Host "      Found: $pyver" -ForegroundColor Green
} catch {
    Write-Host "      ERROR: Python not found!" -ForegroundColor Red
    Write-Host "      Download Python 3.10 from:" -ForegroundColor Red
    Write-Host "      https://www.python.org/downloads/release/python-31011/" -ForegroundColor White
    Write-Host "      IMPORTANT: Tick 'Add Python to PATH' during install." -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# ── 2. Create virtual environment ─────────────────────────────
Write-Host ""
Write-Host "[2/7] Creating virtual environment 'deblur_env'..." -ForegroundColor Yellow
if (Test-Path "deblur_env") {
    Write-Host "      deblur_env already exists, skipping." -ForegroundColor Gray
} else {
    python -m venv deblur_env
    Write-Host "      Created deblur_env" -ForegroundColor Green
}

# ── 3. Activate ───────────────────────────────────────────────
Write-Host ""
Write-Host "[3/7] Activating virtual environment..." -ForegroundColor Yellow
$activate = ".\deblur_env\Scripts\Activate.ps1"
if (Test-Path $activate) {
    & $activate
    Write-Host "      Activated!" -ForegroundColor Green
} else {
    Write-Host "      Activation script not found. Trying pip directly..." -ForegroundColor Yellow
}

# ── 4. Upgrade pip ────────────────────────────────────────────
Write-Host ""
Write-Host "[4/7] Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip --quiet

# ── 5. Detect GPU ─────────────────────────────────────────────
Write-Host ""
Write-Host "[5/7] Detecting NVIDIA GPU..." -ForegroundColor Yellow
$hasGPU = $false
try {
    $nvidiaSMI = & "nvidia-smi" --query-gpu=name --format=csv,noheader 2>$null
    if ($nvidiaSMI) {
        Write-Host "      GPU found: $nvidiaSMI" -ForegroundColor Green
        $hasGPU = $true
    }
} catch {
    Write-Host "      No NVIDIA GPU detected — will install CPU-only PyTorch." -ForegroundColor Yellow
    Write-Host "      (You can still run the demo at ~5 FPS)" -ForegroundColor Gray
}

# ── 6. Install PyTorch ────────────────────────────────────────
Write-Host ""
Write-Host "[6/7] Installing PyTorch..." -ForegroundColor Yellow
if ($hasGPU) {
    Write-Host "      Installing PyTorch 2.1.0 + CUDA 11.8 (GPU)..." -ForegroundColor Cyan
    pip install torch==2.1.0+cu118 torchvision==0.16.0+cu118 `
        --index-url https://download.pytorch.org/whl/cu118 --quiet
} else {
    Write-Host "      Installing PyTorch 2.1.0 CPU-only..." -ForegroundColor Cyan
    pip install torch==2.1.0+cpu torchvision==0.16.0+cpu `
        --index-url https://download.pytorch.org/whl/cpu --quiet
}
Write-Host "      PyTorch installed!" -ForegroundColor Green

# ── 7. Install all other packages ─────────────────────────────
Write-Host ""
Write-Host "[7/7] Installing project dependencies..." -ForegroundColor Yellow
pip install `
    opencv-python `
    Pillow `
    scikit-image `
    ultralytics `
    streamlit `
    matplotlib `
    plotly `
    pandas `
    PyYAML `
    requests `
    tqdm `
    scipy `
    scikit-learn `
    tensorboard `
    pytest `
    pytest-cov `
    --quiet

Write-Host "      All packages installed!" -ForegroundColor Green

# ── Verify ────────────────────────────────────────────────────
Write-Host ""
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Verification" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
python -c @"
import sys
print(f'  Python:     {sys.version.split()[0]}')
try:
    import torch
    print(f'  PyTorch:    {torch.__version__}')
    print(f'  CUDA avail: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'  GPU:        {torch.cuda.get_device_name(0)}')
except ImportError:
    print('  PyTorch:    NOT FOUND')
try:
    import cv2
    print(f'  OpenCV:     {cv2.__version__}')
except:
    print('  OpenCV:     NOT FOUND')
try:
    import streamlit
    print(f'  Streamlit:  {streamlit.__version__}')
except:
    print('  Streamlit:  NOT FOUND')
try:
    import ultralytics
    print(f'  Ultralytics:{ultralytics.__version__}')
except:
    print('  Ultralytics:NOT FOUND')
"@

Write-Host ""
Write-Host "==========================================================" -ForegroundColor Green
Write-Host "  SETUP COMPLETE!" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green
Write-Host ""
Write-Host "  Next steps:" -ForegroundColor White
Write-Host ""
Write-Host "  1. Generate test video:" -ForegroundColor Cyan
Write-Host "     python data\sim_conveyor.py --speed 5.0 --fps 30" -ForegroundColor White
Write-Host ""
Write-Host "  2. Launch dashboard:" -ForegroundColor Cyan
Write-Host "     streamlit run src\demo_dashboard.py" -ForegroundColor White
Write-Host ""
Write-Host "  3. Run tests:" -ForegroundColor Cyan
Write-Host "     pytest tests\ -v" -ForegroundColor White
Write-Host ""
Write-Host "  4. (After training) Run live demo:" -ForegroundColor Cyan
Write-Host "     python src\realtime.py --video data\conveyor_videos\conveyor_sim.mp4" -ForegroundColor White
Write-Host ""
Read-Host "Press Enter to exit"
