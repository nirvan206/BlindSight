# BlindSight 👁️‍🗨️

Real-time obstacle detection and narration for visually impaired users.  
Points a laptop webcam at the world → speaks what it sees, every 2–3 seconds.  
**100% offline. No internet. No API keys. No GPU.**

---

## How it works

```
Camera → YOLOv8n (detect objects) → narrator (build sentence) → Windows SAPI (speak it)
                ↕
         EasyOCR (read signs, background thread)
```

Every 2.5 seconds:
- YOLO tells you what's in frame and where (left / ahead / right) and how far
- EasyOCR reads any visible text (signs, boards)
- The system speaks one short sentence: *"Motorcycle ahead, less than 1 metre. Sign reads: Canteen."*

---

## Requirements

| Requirement | Notes |
|-------------|-------|
| **Windows 10/11** | TTS uses Windows SAPI — Linux/Mac not supported yet |
| **Python 3.11** | 3.12+ breaks several ML packages |
| **Webcam** | Built-in laptop cam works fine |
| **~3 GB disk** | PyTorch + models |

---

## Setup (one time, ~5–10 minutes)

### 1. Install Python 3.11
Download and install from: https://www.python.org/downloads/release/python-3119/  
Pick **Windows installer (64-bit)**.  
✅ Check **"Add python.exe to PATH"** during install.

### 2. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/blindsight.git
cd blindsight
```

### 3. Create a virtual environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

> If you get a script execution error, run this first:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### 4. Install dependencies
```powershell
pip install --prefer-binary -r requirements.txt
```
This downloads PyTorch (~750 MB) and other packages. Takes 3–8 minutes depending on internet speed.

### 5. Run
```powershell
python run.py
```

On **first run**, YOLOv8n (~6 MB) downloads automatically. After that, a window opens showing your webcam feed with bounding boxes. Every 2.5 seconds you'll hear a narration.

Press **`q`** in the video window to quit.

---

## Project structure

```
blindsight/
├── run.py               ← entry point — run this
├── requirements.txt     ← all dependencies
│
└── src/
    ├── pipeline.py      ← main loop
    ├── detector.py      ← YOLOv8 + distance/direction logic
    ├── ocr_reader.py    ← EasyOCR (background thread)
    ├── narrator.py      ← builds the spoken sentence
    ├── tts_engine.py    ← Windows SAPI voice
    └── display.py       ← OpenCV window + bounding boxes
```

---

## Tuning

Open the relevant file and change these constants:

| What to change | File | Variable | Default |
|----------------|------|----------|---------|
| How often it speaks | `src/pipeline.py` | `NARRATION_INTERVAL` | `2.5` (seconds) |
| Detection confidence gate | `src/detector.py` | `CONF_THRESHOLD` | `0.45` |
| Max objects announced | `src/narrator.py` | `MAX_SPOKEN_DETECTIONS` | `2` |
| Priority order | `src/detector.py` | `PRIORITY_CLASSES` | See list |

---

## Troubleshooting

**"Execution policy" error on `.venv\Scripts\Activate.ps1`**  
→ Run: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

**Camera doesn't open**  
→ Change `CAMERA_INDEX = 0` to `1` or `2` in `src/pipeline.py`

**DLL blocked / WinError 4551**  
→ Run in PowerShell from the project folder:
```powershell
Get-ChildItem -Recurse -Path ".venv\" -Include "*.dll","*.pyd" | Unblock-File
```

**No sound**  
→ Check Windows volume. pyttsx3 uses the default audio output device.

---

## Roadmap

- [ ] Android app (TFLite + Kotlin)
- [ ] Hindi OCR support  
- [ ] Fine-tuned YOLO for Indian hazards (manholes, broken tiles, auto-rickshaws)
- [ ] Haptic proximity feedback
- [ ] Crowdsourced hazard mapping
