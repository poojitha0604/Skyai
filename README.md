# SkyAI - YOLO Detection + Classification App

This project runs two YOLO models in a Gradio web app:
- Object detection model: `best.pt`
- Image classification model: `classification.pt`

When you upload an image, the app:
1. Runs object detection and draws boxes/labels.
2. Runs image classification and adds the top class result.
3. Returns a merged annotated image in the browser.

## Requirements

- Python 3.9 to 3.11 recommended
- pip (Python package installer)

## Required Python Packages

Install these packages:
- gradio
- opencv-python
- numpy
- ultralytics

## Installation

### 1) (Recommended) Create and activate a virtual environment

#### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

#### macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install --upgrade pip
pip install gradio opencv-python numpy ultralytics
```

## How to Run

From the project folder, run:

```bash
python app.py
```

After startup, Gradio will print a local URL (usually like `http://127.0.0.1:7860`). Open it in your browser and upload an image.

## Model Files

Keep these model files in the project root:
- `best.pt`
- `classification.pt`

Note: `detection.pt` exists in the folder but is not used by the current code.

## Important Note About Paths

In `app.py`, model paths are currently hardcoded to an absolute Windows path:

- `C:\Users\hpdre\Desktop\MYOLO\skyai\best.pt`
- `C:\Users\hpdre\Desktop\MYOLO\skyai\classification.pt`

If you move this project to another machine/folder, update these paths or change them to relative paths (for example, `best.pt` and `classification.pt`).

## Quick Start (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install gradio opencv-python numpy ultralytics
python app.py
```
