# 🪟 Windows Quickstart Guide

> **You're seeing `conda not recognized`** because Anaconda/Miniconda is not installed.  
> This guide uses plain Python + pip instead — **no conda needed.**

---

## ✅ Option 1 — One-Click Setup (Easiest)

1. Open the `motion_deblur` folder in File Explorer
2. **Double-click `setup_windows.bat`**
3. It automatically:
   - Detects Python
   - Creates a virtual environment
   - Detects your GPU (NVIDIA or CPU-only)
   - Installs PyTorch + all dependencies
4. Done — follow the printed next steps

---

## ✅ Option 2 — Manual PowerShell (Step by Step)

Open **PowerShell** and run these commands one by one:

### Step 1 — Check Python is installed
```powershell
python --version
```
You need **Python 3.10.x**. If not found:
- Download from: https://www.python.org/downloads/release/python-31011/
- During install: ✅ **tick "Add Python to PATH"**

### Step 2 — Navigate to your project folder
```powershell
cd "C:\Users\sai\OneDrive\Desktop\motion_deblur_complete\motion_deblur"
```

### Step 3 — Create a virtual environment
```powershell
python -m venv deblur_env
```

### Step 4 — Activate it
```powershell
.\deblur_env\Scripts\Activate.ps1
```

**If you get a red "execution policy" error:**
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Then run Step 4 again. You should see `(deblur_env)` appear at the start of your prompt.

**Alternative (CMD instead of PowerShell):**
```cmd
deblur_env\Scripts\activate.bat
```

### Step 5 — Upgrade pip
```powershell
python -m pip install --upgrade pip
```

### Step 6 — Install PyTorch

**Do you have an NVIDIA GPU?** (check in Device Manager or run `nvidia-smi`)

**Yes — NVIDIA GPU:**
```powershell
pip install torch==2.1.0+cu118 torchvision==0.16.0+cu118 --index-url https://download.pytorch.org/whl/cu118
```

**No GPU / Not sure:**
```powershell
pip install torch==2.1.0+cpu torchvision==0.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

### Step 7 — Install everything else
```powershell
pip install opencv-python Pillow scikit-image ultralytics streamlit matplotlib plotly pandas PyYAML requests tqdm scipy scikit-learn tensorboard pytest pytest-cov
```

### Step 8 — Verify
```powershell
python -c "import torch, cv2, streamlit; print('OK! Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
```

---

## 🚀 Run the Project

After setup, run these commands (make sure `deblur_env` is activated):

### Generate a test conveyor video
```powershell
python data\sim_conveyor.py --speed 5.0 --fps 30 --duration 10
```
This creates `data\conveyor_videos\conveyor_sim.mp4`

### Launch the dashboard (opens in browser automatically)
```powershell
streamlit run src\demo_dashboard.py
```
Open http://localhost:8501 in your browser.

### Run tests
```powershell
pytest tests\ -v
```

### Live video demo (after training)
```powershell
python src\realtime.py --video data\conveyor_videos\conveyor_sim.mp4
```

### Build training data (requires MVTec AD download)
```powershell
python data\gen_synthetic_blur.py --input_dir data\mvtec_ad --output_dir data\synthetic_blur
```

### Train the model (~6 hours on GPU, days on CPU)
```powershell
python src\training.py --epochs 100 --lr 1e-4 --batch 8
```

### Batch process a video
```powershell
python src\batch_deblur.py --input data\conveyor_videos\conveyor_sim.mp4 --output results\
```

---

## ⚠️ Common Windows Issues & Fixes

| Problem | Fix |
|---------|-----|
| `conda not recognized` | Use `python -m venv` instead (this guide) |
| `Activate.ps1 cannot be loaded` | Run: `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| `python not recognized` | Reinstall Python and tick "Add to PATH" |
| `pip not recognized` | Use `python -m pip install ...` |
| `CUDA not available` | Install NVIDIA drivers + use cu118 torch build |
| `DLL load failed` for torch | Install [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) |
| Streamlit port in use | `streamlit run src\demo_dashboard.py --server.port 8502` |
| Long OneDrive path issues | Copy project to `C:\projects\motion_deblur` instead |

---

## 📋 Keep the Environment Active

Every time you open a new terminal, re-activate before running any commands:

```powershell
# PowerShell
cd "C:\Users\sai\OneDrive\Desktop\motion_deblur_complete\motion_deblur"
.\deblur_env\Scripts\Activate.ps1

# CMD
cd "C:\Users\sai\OneDrive\Desktop\motion_deblur_complete\motion_deblur"
deblur_env\Scripts\activate.bat
```

You'll know it's active when you see `(deblur_env)` at the start of the prompt.
