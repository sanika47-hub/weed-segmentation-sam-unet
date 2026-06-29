from pathlib import Path
import shutil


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

DASHBOARD_SOURCE_OPTIONS = [
    PROJECT_ROOT / "performance_dashboard",
    CLEAN_ROOT / "performance_dashboard",
]

DASHBOARD_DEST = VISUAL_RESULTS_DIR / "performance_dashboard"


def ensure_dir(folder_path):
    folder_path.mkdir(parents=True, exist_ok=True)


def write_lines(file_path, lines):
    ensure_dir(file_path.parent)
    file_path.write_text("\n".join(lines), encoding="utf-8")
    print("Created:", file_path)


def copy_file_if_exists(source_path, destination_folder):
    ensure_dir(destination_folder)

    if source_path.exists():
        destination_path = destination_folder / source_path.name
        shutil.copy2(source_path, destination_path)
        print("Copied:", destination_path)
    else:
        print("Missing, skipped:", source_path)


def copy_folder_if_exists(source_folder, destination_folder):
    if source_folder.exists():
        if destination_folder.exists():
            shutil.rmtree(destination_folder)

        shutil.copytree(source_folder, destination_folder)
        print("Copied folder:", destination_folder)
    else:
        print("Missing folder, skipped:", source_folder)


required_folders = [
    DOCS_DIR,
    SCREENSHOTS_DIR,
    UI_DIR,
    DASHBOARD_CODE_DIR,
    VISUAL_RESULTS_DIR,
    MODELS_DIR,
    ONNX_DIR,
    DATASET_DIR,
]

for folder in required_folders:
    ensure_dir(folder)


copy_file_if_exists(PREMIUM_UI_SOURCE, UI_DIR)
copy_file_if_exists(DASHBOARD_SOURCE, DASHBOARD_CODE_DIR)

for dashboard_source in DASHBOARD_SOURCE_OPTIONS:
    if dashboard_source.exists():
        copy_folder_if_exists(dashboard_source, DASHBOARD_DEST)
        break


requirements_lines = [
    "torch",
    "torchvision",
    "opencv-python",
    "pillow",
    "numpy",
    "matplotlib",
    "onnx",
    "onnxruntime",
    "onnxscript",
    "gradio",
    "segment-anything",
    "tqdm",
]

write_lines(CLEAN_ROOT / "requirements.txt", requirements_lines)
write_lines(DOCS_DIR / "requirements.txt", requirements_lines)


gitignore_lines = [
    "__pycache__/",
    "*.pyc",
    ".ipynb_checkpoints/",
    ".vscode/",
    "venv/",
    "env/",
    ".venv/",
    "",
    "# Large files",
    "*.pth",
    "*.onnx",
    "*.onnx.data",
    "sam_models/",
    "CottonWeedDet3/",
    "final_dataset/",
    "",
    "# OS files",
    ".DS_Store",
    "Thumbs.db",
]

write_lines(CLEAN_ROOT / ".gitignore", gitignore_lines)


readme_lines = [
    "# Semantic Segmentation for Weed Detection using SAM and U-Net",
    "",
    "## Overview",
    "",
    "This project performs semantic segmentation for weed detection in agricultural field images.",
    "The model predicts weed regions at pixel level and classifies them into three weed species.",
    "",
    "The original dataset had bounding-box annotations, so Segment Anything Model was used to generate pseudo segmentation masks.",
    "These masks were then used to train a U-Net model.",
    "",
    "This is not crop-vs-weed segmentation because the dataset does not contain a separate crop class.",
    "The project focuses on weed species segmentation.",
    "",
    "## Classes",
    "",
    "| Class ID | Class Name |",
    "|---|---|",
    "| 0 | Background |",
    "| 1 | Carpetweed |",
    "| 2 | Morningglory |",
    "| 3 | Palmer Amaranth |",
    "",
    "Background includes soil, shadows, non-target greenery, and unannotated regions.",
    "",
    "## Dataset",
    "",
    "Dataset used: CottonWeedDet3",
    "",
    "| Split | Images | Masks |",
    "|---|---:|---:|",
    "| Train | 676 | 676 |",
    "| Validation | 84 | 84 |",
    "| Test | 86 | 86 |",
    "",
    "Total clean image-mask pairs: 846",
    "",
    "## Methodology",
    "",
    "Images -> Bounding-box Annotations -> SAM-generated Pseudo Masks -> U-Net Training -> Evaluation -> ONNX Export -> UI Demo",
    "",
    "## Final Results",
    "",
    "| Metric | Value |",
    "|---|---:|",
    "| Overall Pixel Accuracy | 83.89% |",
    "| Mean Weed IoU | 27.79% |",
    "| Mean Weed Dice Score | 42.50% |",
    "",
    "## Class-wise Results",
    "",
    "| Class | IoU | Dice |",
    "|---|---:|---:|",
    "| Background | 0.8440 | 0.9154 |",
    "| Carpetweed | 0.2264 | 0.3692 |",
    "| Morningglory | 0.1840 | 0.3108 |",
    "| Palmer Amaranth | 0.4234 | 0.5949 |",
    "",
    "## Model Files",
    "",
    "- Final PyTorch model: best_unet_aug_earlystop_model.pth",
    "- Final ONNX model: best_unet_aug_earlystop_model_stable.onnx",
    "- PyTorch vs ONNX Pixel Agreement: 99.9977%",
    "",
    "## UI Demo",
    "",
    "A premium agriculture-themed Gradio UI was created for inference demonstration.",
    "",
    "Run UI:",
    "",
    "```bash",
    "python 06_visualization_and_demo_code/70_premium_agro_ui.py",
    "```",
    "",
    "Open:",
    "",
    "```text",
    "http://127.0.0.1:7860",
    "```",
    "",
    "## Folder Structure",
    "",
    "```text",
    "Weed_Segmentation_CLEAN_FINAL/",
    "├── 01_core_code/",
    "├── 02_sam_mask_generation_code/",
    "├── 03_dataset_preparation_code/",
    "├── 04_training_code/",
    "├── 05_evaluation_code/",
    "├── 06_visualization_and_demo_code/",
    "├── 07_onnx_and_benchmark_code/",
    "├── 08_models/",
    "├── 09_onnx_models/",
    "├── 10_metrics_and_logs/",
    "├── 11_visual_results/",
    "├── 12_dataset/",
    "├── 13_documentation/",
    "├── screenshots/",
    "├── requirements.txt",
    "├── .gitignore",
    "└── README.md",
    "```",
    "",
    "## Limitations",
    "",
    "- Crop class is not separately annotated.",
    "- Only three weed species are segmented.",
    "- Masks are SAM-generated pseudo masks, not manually corrected masks.",
    "- UI runs locally.",
    "",
    "## Conclusion",
    "",
    "This project builds a complete weed segmentation pipeline using SAM-generated pseudo masks and U-Net.",
    "It includes dataset preparation, model training, evaluation, ONNX export, benchmarking, and a Gradio-based UI demo.",
]

write_lines(CLEAN_ROOT / "README.md", readme_lines)


run_order_lines = [
    "Recommended Run Order",
    "=====================",
    "",
    "1. Dataset preparation",
    "2. Dataset loader test",
    "3. Model architecture check",
    "4. Final training",
    "5. Final evaluation",
    "6. Visual result generation",
    "7. ONNX export and verification",
    "8. Performance dashboard generation",
    "9. Premium Gradio UI demo",
]

write_lines(DOCS_DIR / "RUN_ORDER.txt", run_order_lines)


summary_lines = [
    "Project Summary",
    "===============",
    "",
    "Title: Semantic Segmentation for Weed Detection using SAM-generated Pseudo Masks and U-Net",
    "",
    "Dataset: CottonWeedDet3",
    "Final dataset: 846 clean image-mask pairs",
    "Train: 676",
    "Validation: 84",
    "Test: 86",
    "",
    "Classes:",
    "0 = Background",
    "1 = Carpetweed",
    "2 = Morningglory",
    "3 = Palmer Amaranth",
    "",
    "Final model: U-Net",
    "Final PyTorch weight: best_unet_aug_earlystop_model.pth",
    "Final ONNX model: best_unet_aug_earlystop_model_stable.onnx",
    "",
    "Final Results:",
    "Overall Pixel Accuracy: 83.89%",
    "Mean Weed IoU: 27.79%",
    "Mean Weed Dice Score: 42.50%",
    "",
    "Benchmark:",
    "GPU: NVIDIA GeForce RTX 4070",
    "Best pure model FPS: 46.37 FPS",
    "Best time per image: 21.56 ms",
]

write_lines(DOCS_DIR / "PROJECT_SUMMARY.txt", summary_lines)


checklist_lines = [
    "Final Deliverable Checklist",
    "===========================",
    "",
    "[DONE] Clean modular project folder",
    "[DONE] README.md",
    "[DONE] requirements.txt",
    "[DONE] .gitignore",
    "[DONE] Dataset preparation code",
    "[DONE] SAM mask generation code",
    "[DONE] U-Net model code",
    "[DONE] Training pipeline",
    "[DONE] Evaluation scripts",
    "[DONE] Final PyTorch model weights",
    "[DONE] Final ONNX model",
    "[DONE] ONNX verification",
    "[DONE] Inference demo script",
    "[DONE] Premium Gradio UI",
    "[DONE] Performance dashboard code",
    "[DONE] Class-wise IoU and Dice metrics",
    "[DONE] Confusion matrix",
    "[DONE] Inference speed benchmark",
    "",
    "[PENDING] Add final screenshots",
    "[PENDING] Add final report PDF/DOCX",
    "[PENDING] Add final presentation PPT",
    "[PENDING] Upload GitHub repository",
]

write_lines(DOCS_DIR / "FINAL_DELIVERABLE_CHECKLIST.txt", checklist_lines)


weights_lines = [
    "Model Weights",
    "=============",
    "",
    "Final PyTorch model:",
    "best_unet_aug_earlystop_model.pth",
    "",
    "If uploading to GitHub, model weights may exceed GitHub file size limits.",
    "Use Google Drive or GitHub Releases if needed.",
]

write_lines(MODELS_DIR / "README_weights.txt", weights_lines)


onnx_lines = [
    "ONNX Model",
    "==========",
    "",
    "Final stable ONNX model:",
    "best_unet_aug_earlystop_model_stable.onnx",
    "",
    "ONNX verification:",
    "PyTorch vs ONNX pixel agreement = 99.9977%",
]

write_lines(ONNX_DIR / "README_onnx.txt", onnx_lines)


dataset_lines = [
    "Dataset Information",
    "===================",
    "",
    "Dataset used: CottonWeedDet3",
    "",
    "The original dataset had bounding-box annotations.",
    "SAM was used to generate pseudo segmentation masks.",
    "",
    "Final clean split:",
    "Train: 676 images and masks",
    "Validation: 84 images and masks",
    "Test: 86 images and masks",
    "",
    "Classes:",
    "0 = Background",
    "1 = Carpetweed",
    "2 = Morningglory",
    "3 = Palmer Amaranth",
    "",
    "The full dataset is not recommended for GitHub upload due to size.",
]

write_lines(DATASET_DIR / "README_dataset.txt", dataset_lines)


screenshot_lines = [
    "Screenshots to Add",
    "==================",
    "",
    "Add these screenshots for README, report, and PPT:",
    "",
    "1. dataset_sample.png",
    "2. sam_mask_generation.png",
    "3. classwise_iou_dice_graph.png",
    "4. confusion_matrix.png",
    "5. normalized_confusion_matrix.png",
    "6. final_summary_metrics_graph.png",
    "7. experiment_comparison_graph.png",
    "8. inference_speed_graph.png",
    "9. final_prediction_overlay.png",
    "10. ui_home.png",
    "11. ui_prediction.png",
    "12. folder_structure.png",
]

write_lines(SCREENSHOTS_DIR / "README_screenshots.txt", screenshot_lines)


for folder in required_folders:
    gitkeep_path = folder / ".gitkeep"
    if not gitkeep_path.exists():
        gitkeep_path.write_text("", encoding="utf-8")


print("\n==================================================")
print("REQUIRED FINAL FILES CREATED SUCCESSFULLY")
print("==================================================")
print("Clean folder:", CLEAN_ROOT)
print("\nCreated/updated:")
print("- README.md")
print("- requirements.txt")
print("- .gitignore")
print("- documentation files")
print("- model README")
print("- ONNX README")
print("- dataset README")
print("- screenshots checklist")
print("- UI copied if available")
print("- dashboard copied if available")