from pathlib import Path
import shutil


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(r"C:\Users\Admin\Desktop\Weed detection sk")

CLEAN_ROOT = PROJECT_ROOT / "Weed_Segmentation_CLEAN_FINAL"

DOCS_DIR = CLEAN_ROOT / "13_documentation"
SCREENSHOTS_DIR = CLEAN_ROOT / "screenshots"
UI_DIR = CLEAN_ROOT / "06_visualization_and_demo_code"
DASHBOARD_CODE_DIR = CLEAN_ROOT / "07_onnx_and_benchmark_code"
VISUAL_RESULTS_DIR = CLEAN_ROOT / "11_visual_results"
MODELS_DIR = CLEAN_ROOT / "08_models"
ONNX_DIR = CLEAN_ROOT / "09_onnx_models"
DATASET_DIR = CLEAN_ROOT / "12_dataset"

PREMIUM_UI_SOURCE = PROJECT_ROOT / "70_premium_agro_ui.py"
DASHBOARD_SOURCE = PROJECT_ROOT / "71_generate_performance_dashboard.py"

PERFORMANCE_DASHBOARD_SOURCE_OPTIONS = [
    PROJECT_ROOT / "performance_dashboard",
    CLEAN_ROOT / "performance_dashboard",
]

PERFORMANCE_DASHBOARD_DEST = VISUAL_RESULTS_DIR / "performance_dashboard"


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print("Created:", path)


def copy_file_if_exists(source, destination_dir):
    ensure_dir(destination_dir)

    if source.exists():
        destination = destination_dir / source.name
        shutil.copy2(source, destination)
        print("Copied:", destination)
    else:
        print("Missing, skipped:", source)


def copy_folder_if_exists(source, destination):
    if source.exists():
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination)
        print("Copied folder:", destination)
    else:
        print("Missing folder, skipped:", source)


# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

required_dirs = [
    DOCS_DIR,
    SCREENSHOTS_DIR,
    UI_DIR,
    DASHBOARD_CODE_DIR,
    VISUAL_RESULTS_DIR,
    MODELS_DIR,
    ONNX_DIR,
    DATASET_DIR,
]

for folder in required_dirs:
    ensure_dir(folder)


# ============================================================
# COPY PREMIUM UI AND DASHBOARD CODE
# ============================================================

copy_file_if_exists(PREMIUM_UI_SOURCE, UI_DIR)
copy_file_if_exists(DASHBOARD_SOURCE, DASHBOARD_CODE_DIR)


# ============================================================
# COPY PERFORMANCE DASHBOARD RESULTS
# ============================================================

for dashboard_source in PERFORMANCE_DASHBOARD_SOURCE_OPTIONS:
    if dashboard_source.exists():
        copy_folder_if_exists(dashboard_source, PERFORMANCE_DASHBOARD_DEST)
        break
else:
    print("Performance dashboard folder not found yet. Run 71_generate_performance_dashboard.py first.")


# ============================================================
# REQUIREMENTS
# ============================================================

requirements_text = """torch
torchvision
opencv-python
pillow
numpy
matplotlib
onnx
onnxruntime
onnxscript
gradio
segment-anything
tqdm
"""

write_text(CLEAN_ROOT / "requirements.txt", requirements_text)
write_text(DOCS_DIR / "requirements.txt", requirements_text)


# ============================================================
# GITIGNORE
# ============================================================

gitignore_text = """__pycache__/
*.pyc
.ipynb_checkpoints/
.vscode/
venv/
env/
.venv/

# Large files: keep locally or upload separately using Drive/GitHub Releases
*.pth
*.onnx
*.onnx.data
sam_models/
CottonWeedDet3/
final_dataset/

# OS files
.DS_Store
Thumbs.db
"""

write_text(CLEAN_ROOT / ".gitignore", gitignore_text)


# ============================================================
# SHORT README
# ============================================================

readme_text = """# Semantic Segmentation for Weed Detection using SAM and U-Net

## Overview

This project performs semantic segmentation for weed detection in agricultural field images. The model predicts weed regions at pixel level and classifies them into three weed species.

The original dataset had bounding-box annotations, so Segment Anything Model (SAM) was used to generate pseudo segmentation masks. These masks were then used to train a U-Net model.

This is not crop-vs-weed segmentation because the dataset does not contain a separate crop class. The project focuses on weed species segmentation.

## Classes

| Class ID | Class Name |
|---|---|
| 0 | Background |
| 1 | Carpetweed |
| 2 | Morningglory |
| 3 | Palmer Amaranth |

Background includes soil, shadows, non-target greenery, and unannotated regions.

## Dataset

Dataset used: CottonWeedDet3

Final clean dataset:

| Split | Images | Masks |
|---|---:|---:|
| Train | 676 | 676 |
| Validation | 84 | 84 |
| Test | 86 | 86 |

Total clean image-mask pairs: 846

## Methodology

```text
Images
  ↓
Bounding-box Annotations
  ↓
SAM-generated Pseudo Masks
  ↓
Clean Image-Mask Dataset
  ↓
U-Net Training
  ↓
Evaluation
  ↓
ONNX Export
  ↓
Inference Demo + Gradio UI
```
"""