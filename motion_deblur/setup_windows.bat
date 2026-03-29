@echo off
:: ============================================================
:: setup_windows.bat — One-click setup for Windows CMD users
:: Double-click this file OR run from CMD inside motion_deblur\
:: ============================================================

echo.
echo ===========================================================
echo   Adaptive Motion Deblurring -- Windows Setup (CMD)
echo ===========================================================
echo.

:: Check Python
echo [1/6] Checking Python...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python not found!
    echo Download from: https://www.python.org/downloads/release/python-31011/
    echo IMPORTANT: Check "Add Python to PATH" during install.
    pause
    exit /b 1
)
python --version
echo      OK

:: Create venv
echo.
echo [2/6] Creating virtual environment...
if exist deblur_env (
    echo      deblur_env already exists, skipping.
) else (
    python -m venv deblur_env
    echo      Created deblur_env
)

:: Activate
echo.
echo [3/6] Activating environment...
call deblur_env\Scripts\activate.bat
echo      Activated!

:: Upgrade pip
echo.
echo [4/6] Upgrading pip...
python -m pip install --upgrade pip --quiet

:: Detect GPU
echo.
echo [5/6] Installing PyTorch...
nvidia-smi >nul 2>&1
if %errorlevel% equ 0 (
    echo      NVIDIA GPU detected - installing CUDA version...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --quiet
) else (
    echo      No GPU detected - installing CPU version...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --quiet
)

:: Install deps
echo.
echo [6/6] Installing all dependencies...
pip install opencv-python Pillow scikit-image ultralytics streamlit matplotlib plotly pandas PyYAML requests tqdm scipy scikit-learn tensorboard pytest pytest-cov --quiet
echo      Done!

:: Verify
echo.
echo ===========================================================
echo   Verifying Installation
echo ===========================================================
python -c "import torch, cv2, streamlit; print('  PyTorch:', torch.__version__); print('  CUDA:', torch.cuda.is_available()); print('  OpenCV:', cv2.__version__); print('  Streamlit:', streamlit.__version__)"

echo.
echo ===========================================================
echo   SETUP COMPLETE!
echo ===========================================================
echo.
echo   NEXT STEPS:
echo.
echo   1. Generate test video:
echo      python data\sim_conveyor.py --speed 5.0 --fps 30
echo.
echo   2. Launch Streamlit dashboard:
echo      streamlit run src\demo_dashboard.py
echo.
echo   3. Run tests:
echo      pytest tests\ -v
echo.
echo   4. Build PSF subspace + training data:
echo      python data\gen_synthetic_blur.py --input_dir data\mvtec_ad
echo.
echo   5. Train the model:
echo      python src\training.py --epochs 100 --lr 1e-4 --batch 8
echo.
pause
