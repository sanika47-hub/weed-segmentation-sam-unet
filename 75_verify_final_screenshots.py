from pathlib import Path
from PIL import Image


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(r"C:\Users\Admin\Desktop\Weed detection sk")

SCREENSHOTS_FOLDER = (
    PROJECT_ROOT
    / "Weed_Segmentation_CLEAN_FINAL"
    / "screenshots"
)

OUTPUT_STATUS_FILE = (
    SCREENSHOTS_FOLDER
    / "FINAL_SCREENSHOT_STATUS.txt"
)


# ============================================================
# REQUIRED SCREENSHOTS
# ============================================================

required_screenshots = [
    "dataset_sample.png",
    "sam_mask_generation.png",
    "classwise_iou_dice_graph.png",
    "confusion_matrix.png",
    "normalized_confusion_matrix.png",
    "final_summary_metrics_graph.png",
    "experiment_comparison_graph.png",
    "inference_speed_graph.png",
    "final_prediction_overlay.png",
    "ui_home.png",
    "ui_prediction.png",
    "folder_structure.png",
]


# ============================================================
# CHECK SCREENSHOTS
# ============================================================

print("\n==========================================")
print("FINAL SCREENSHOT VERIFICATION")
print("==========================================")

status_lines = []

status_lines.append("Final Screenshot Verification")
status_lines.append("=============================")
status_lines.append("")

missing_files = []
present_files = []

for file_name in required_screenshots:

    file_path = SCREENSHOTS_FOLDER / file_name

    if file_path.exists():

        try:
            image = Image.open(file_path)
            width, height = image.size

            file_size_mb = file_path.stat().st_size / (1024 * 1024)

            line = (
                "[OK] "
                + file_name
                + " | "
                + str(width)
                + " x "
                + str(height)
                + " | "
                + str(round(file_size_mb, 2))
                + " MB"
            )

            present_files.append(file_name)

        except Exception as error:

            line = (
                "[ERROR] "
                + file_name
                + " exists but could not be opened. Error: "
                + str(error)
            )

            missing_files.append(file_name)

    else:

        line = "[MISSING] " + file_name
        missing_files.append(file_name)

    print(line)
    status_lines.append(line)


# ============================================================
# FINAL SUMMARY
# ============================================================

status_lines.append("")
status_lines.append("Summary")
status_lines.append("-------")
status_lines.append("Required screenshots: " + str(len(required_screenshots)))
status_lines.append("Present screenshots: " + str(len(present_files)))
status_lines.append("Missing/problem screenshots: " + str(len(missing_files)))

print("\n==========================================")
print("SUMMARY")
print("==========================================")

print("Required screenshots:", len(required_screenshots))
print("Present screenshots:", len(present_files))
print("Missing/problem screenshots:", len(missing_files))

if len(missing_files) == 0:

    print("\nALL SCREENSHOTS ARE READY.")
    print("Now you can create final report and PPT.")

    status_lines.append("")
    status_lines.append("FINAL STATUS: ALL SCREENSHOTS ARE READY.")

else:

    print("\nSome screenshots are missing/problematic:")
    for file_name in missing_files:
        print("-", file_name)

    status_lines.append("")
    status_lines.append("Missing/problem screenshots:")
    for file_name in missing_files:
        status_lines.append("- " + file_name)

    status_lines.append("")
    status_lines.append("FINAL STATUS: FIX MISSING SCREENSHOTS BEFORE REPORT/PPT.")


# ============================================================
# SAVE STATUS FILE
# ============================================================

OUTPUT_STATUS_FILE.write_text(
    "\n".join(status_lines),
    encoding="utf-8"
)

print("\nSaved status file:")
print(OUTPUT_STATUS_FILE)