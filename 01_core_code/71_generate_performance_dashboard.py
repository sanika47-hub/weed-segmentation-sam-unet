import os
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from final_dataset_class_safe import WeedSegmentationDataset
from a48_unet_model import UNet


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = r"C:\Users\Admin\Desktop\Weed detection sk"

TEST_IMAGE_FOLDER = os.path.join(
    PROJECT_ROOT,
    "CottonWeedDet3",
    "final_dataset",
    "test",
    "images"
)

TEST_MASK_FOLDER = os.path.join(
    PROJECT_ROOT,
    "CottonWeedDet3",
    "final_dataset",
    "test",
    "masks"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "best_unet_aug_earlystop_model.pth"
)

OUTPUT_FOLDER = os.path.join(
    PROJECT_ROOT,
    "performance_dashboard"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = 256
NUM_CLASSES = 4
BATCH_SIZE = 4

CLASS_NAMES = [
    "Background",
    "Carpetweed",
    "Morningglory",
    "Palmer Amaranth"
]


# ============================================================
# DEVICE
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# LOAD DATASET
# ============================================================

test_dataset = WeedSegmentationDataset(
    image_folder=TEST_IMAGE_FOLDER,
    mask_folder=TEST_MASK_FOLDER,
    image_size=IMAGE_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test samples:", len(test_dataset))


# ============================================================
# LOAD MODEL
# ============================================================

model = UNet(
    in_channels=3,
    out_channels=NUM_CLASSES
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model = model.to(device)
model.eval()

print("Final model loaded successfully")


# ============================================================
# CONFUSION MATRIX
# ============================================================

confusion_matrix = np.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=np.int64
)

total_correct_pixels = 0
total_pixels = 0


# ============================================================
# EVALUATION LOOP
# ============================================================

with torch.no_grad():

    for batch_index, (images, masks) in enumerate(test_loader):

        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        total_correct_pixels += (
            predictions == masks
        ).sum().item()

        total_pixels += masks.numel()

        predictions_np = predictions.cpu().numpy()
        masks_np = masks.cpu().numpy()

        for true_class in range(NUM_CLASSES):

            for predicted_class in range(NUM_CLASSES):

                confusion_matrix[true_class, predicted_class] += np.logical_and(
                    masks_np == true_class,
                    predictions_np == predicted_class
                ).sum()

        print(
            "Processed batch",
            batch_index + 1,
            "/",
            len(test_loader)
        )


# ============================================================
# METRIC CALCULATION
# ============================================================

pixel_accuracy = total_correct_pixels / total_pixels

class_iou = []
class_dice = []
class_precision = []
class_recall = []

for class_id in range(NUM_CLASSES):

    true_positive = confusion_matrix[class_id, class_id]

    false_positive = confusion_matrix[:, class_id].sum() - true_positive

    false_negative = confusion_matrix[class_id, :].sum() - true_positive

    true_total = confusion_matrix[class_id, :].sum()

    predicted_total = confusion_matrix[:, class_id].sum()

    iou = true_positive / (
        true_positive + false_positive + false_negative + 1e-7
    )

    dice = (2 * true_positive) / (
        (2 * true_positive) + false_positive + false_negative + 1e-7
    )

    precision = true_positive / (
        predicted_total + 1e-7
    )

    recall = true_positive / (
        true_total + 1e-7
    )

    class_iou.append(float(iou))
    class_dice.append(float(dice))
    class_precision.append(float(precision))
    class_recall.append(float(recall))


mean_weed_iou = np.mean(class_iou[1:])
mean_weed_dice = np.mean(class_dice[1:])


# ============================================================
# PRINT FINAL METRICS
# ============================================================

print("\n==============================")
print("FINAL PERFORMANCE METRICS")
print("==============================")

print("Overall Pixel Accuracy:", pixel_accuracy)
print("Overall Pixel Accuracy (%):", pixel_accuracy * 100)

print("Mean Weed IoU:", mean_weed_iou)
print("Mean Weed IoU (%):", mean_weed_iou * 100)

print("Mean Weed Dice:", mean_weed_dice)
print("Mean Weed Dice (%):", mean_weed_dice * 100)

for class_id in range(NUM_CLASSES):

    print("\nClass:", CLASS_NAMES[class_id])
    print("IoU:", class_iou[class_id])
    print("Dice:", class_dice[class_id])
    print("Precision:", class_precision[class_id])
    print("Recall:", class_recall[class_id])


# ============================================================
# SAVE CLASSWISE METRICS CSV
# ============================================================

csv_path = os.path.join(
    OUTPUT_FOLDER,
    "classwise_metrics.csv"
)

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class ID",
        "Class Name",
        "IoU",
        "Dice Score",
        "Precision",
        "Recall"
    ])

    for class_id in range(NUM_CLASSES):

        writer.writerow([
            class_id,
            CLASS_NAMES[class_id],
            class_iou[class_id],
            class_dice[class_id],
            class_precision[class_id],
            class_recall[class_id]
        ])

print("\nSaved classwise metrics CSV:")
print(csv_path)


# ============================================================
# SAVE SUMMARY TXT
# ============================================================

summary_path = os.path.join(
    OUTPUT_FOLDER,
    "final_performance_summary.txt"
)

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("Final Performance Dashboard Summary\n")
    file.write("===================================\n\n")

    file.write("Model: best_unet_aug_earlystop_model.pth\n")
    file.write("Architecture: U-Net\n")
    file.write("Image size: 256 x 256\n")
    file.write("Classes: Background, Carpetweed, Morningglory, Palmer Amaranth\n\n")

    file.write("Overall Pixel Accuracy: " + str(pixel_accuracy) + "\n")
    file.write("Overall Pixel Accuracy (%): " + str(pixel_accuracy * 100) + "\n\n")

    file.write("Mean Weed IoU: " + str(mean_weed_iou) + "\n")
    file.write("Mean Weed IoU (%): " + str(mean_weed_iou * 100) + "\n\n")

    file.write("Mean Weed Dice: " + str(mean_weed_dice) + "\n")
    file.write("Mean Weed Dice (%): " + str(mean_weed_dice * 100) + "\n\n")

    file.write("Class-wise Metrics:\n")

    for class_id in range(NUM_CLASSES):

        file.write("\n" + CLASS_NAMES[class_id] + "\n")
        file.write("IoU: " + str(class_iou[class_id]) + "\n")
        file.write("Dice: " + str(class_dice[class_id]) + "\n")
        file.write("Precision: " + str(class_precision[class_id]) + "\n")
        file.write("Recall: " + str(class_recall[class_id]) + "\n")

print("Saved summary TXT:")
print(summary_path)


# ============================================================
# GRAPH 1: CLASSWISE IOU AND DICE
# ============================================================

x = np.arange(NUM_CLASSES)
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    class_iou,
    width,
    label="IoU"
)

plt.bar(
    x + width / 2,
    class_dice,
    width,
    label="Dice Score"
)

plt.xticks(
    x,
    CLASS_NAMES,
    rotation=20
)

plt.ylabel("Score")
plt.title("Class-wise IoU and Dice Score")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

classwise_graph_path = os.path.join(
    OUTPUT_FOLDER,
    "classwise_iou_dice_graph.png"
)

plt.savefig(
    classwise_graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved graph:")
print(classwise_graph_path)


# ============================================================
# GRAPH 2: CONFUSION MATRIX
# ============================================================

plt.figure(figsize=(8, 7))

plt.imshow(
    confusion_matrix,
    interpolation="nearest"
)

plt.title("Pixel-wise Confusion Matrix")
plt.colorbar()

tick_marks = np.arange(NUM_CLASSES)

plt.xticks(
    tick_marks,
    CLASS_NAMES,
    rotation=35
)

plt.yticks(
    tick_marks,
    CLASS_NAMES
)

plt.xlabel("Predicted Class")
plt.ylabel("True Class")

for i in range(NUM_CLASSES):

    for j in range(NUM_CLASSES):

        plt.text(
            j,
            i,
            str(confusion_matrix[i, j]),
            ha="center",
            va="center",
            fontsize=8
        )

plt.tight_layout()

confusion_matrix_path = os.path.join(
    OUTPUT_FOLDER,
    "confusion_matrix.png"
)

plt.savefig(
    confusion_matrix_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved confusion matrix:")
print(confusion_matrix_path)


# ============================================================
# GRAPH 3: NORMALIZED CONFUSION MATRIX
# ============================================================

row_sums = confusion_matrix.sum(
    axis=1,
    keepdims=True
)

normalized_confusion_matrix = confusion_matrix / (
    row_sums + 1e-7
)

plt.figure(figsize=(8, 7))

plt.imshow(
    normalized_confusion_matrix,
    interpolation="nearest",
    vmin=0,
    vmax=1
)

plt.title("Normalized Pixel-wise Confusion Matrix")
plt.colorbar()

plt.xticks(
    tick_marks,
    CLASS_NAMES,
    rotation=35
)

plt.yticks(
    tick_marks,
    CLASS_NAMES
)

plt.xlabel("Predicted Class")
plt.ylabel("True Class")

for i in range(NUM_CLASSES):

    for j in range(NUM_CLASSES):

        plt.text(
            j,
            i,
            str(round(normalized_confusion_matrix[i, j], 3)),
            ha="center",
            va="center",
            fontsize=9
        )

plt.tight_layout()

normalized_confusion_matrix_path = os.path.join(
    OUTPUT_FOLDER,
    "normalized_confusion_matrix.png"
)

plt.savefig(
    normalized_confusion_matrix_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved normalized confusion matrix:")
print(normalized_confusion_matrix_path)


# ============================================================
# GRAPH 4: FINAL SUMMARY BAR GRAPH
# ============================================================

summary_labels = [
    "Pixel Accuracy",
    "Mean Weed IoU",
    "Mean Weed Dice"
]

summary_values = [
    pixel_accuracy,
    mean_weed_iou,
    mean_weed_dice
]

plt.figure(figsize=(8, 6))

plt.bar(
    summary_labels,
    summary_values
)

plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Final Model Summary Metrics")

for index, value in enumerate(summary_values):

    plt.text(
        index,
        value + 0.02,
        str(round(value * 100, 2)) + "%",
        ha="center",
        fontsize=11
    )

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

summary_graph_path = os.path.join(
    OUTPUT_FOLDER,
    "final_summary_metrics_graph.png"
)

plt.savefig(
    summary_graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved summary graph:")
print(summary_graph_path)


# ============================================================
# GRAPH 5: EXPERIMENT COMPARISON
# ============================================================

experiment_names = [
    "Weighted CE",
    "CE + Dice",
    "Aug + Early Stop"
]

experiment_mean_weed_iou = [
    0.1044,
    0.1230,
    0.2779
]

experiment_mean_weed_dice = [
    0.1850,
    0.2110,
    0.4250
]

x = np.arange(len(experiment_names))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    experiment_mean_weed_iou,
    width,
    label="Mean Weed IoU"
)

plt.bar(
    x + width / 2,
    experiment_mean_weed_dice,
    width,
    label="Mean Weed Dice"
)

plt.xticks(
    x,
    experiment_names
)

plt.ylabel("Score")
plt.title("Experiment Comparison")
plt.ylim(0, 0.55)
plt.legend()
plt.grid(axis="y", alpha=0.3)

for index, value in enumerate(experiment_mean_weed_iou):

    plt.text(
        index - width / 2,
        value + 0.015,
        str(round(value * 100, 2)) + "%",
        ha="center",
        fontsize=9
    )

for index, value in enumerate(experiment_mean_weed_dice):

    plt.text(
        index + width / 2,
        value + 0.015,
        str(round(value * 100, 2)) + "%",
        ha="center",
        fontsize=9
    )

plt.tight_layout()

experiment_graph_path = os.path.join(
    OUTPUT_FOLDER,
    "experiment_comparison_graph.png"
)

plt.savefig(
    experiment_graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved experiment comparison graph:")
print(experiment_graph_path)


# ============================================================
# GRAPH 6: INFERENCE SPEED BENCHMARK
# ============================================================

batch_sizes = [
    "Batch 1",
    "Batch 2",
    "Batch 4",
    "Batch 8"
]

pure_fps = [
    14.49,
    21.92,
    30.05,
    46.37
]

ms_per_image = [
    69.01,
    45.62,
    33.27,
    21.56
]

plt.figure(figsize=(9, 6))

plt.plot(
    batch_sizes,
    pure_fps,
    marker="o",
    linewidth=2,
    label="FPS"
)

plt.ylabel("Frames Per Second")
plt.title("Inference Speed Benchmark on RTX 4070")
plt.grid(alpha=0.3)

for index, value in enumerate(pure_fps):

    plt.text(
        index,
        value + 1,
        str(value),
        ha="center",
        fontsize=10
    )

plt.tight_layout()

speed_graph_path = os.path.join(
    OUTPUT_FOLDER,
    "inference_speed_graph.png"
)

plt.savefig(
    speed_graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved inference speed graph:")
print(speed_graph_path)


# ============================================================
# SAVE DASHBOARD README
# ============================================================

dashboard_readme_path = os.path.join(
    OUTPUT_FOLDER,
    "README_dashboard.txt"
)

with open(dashboard_readme_path, "w", encoding="utf-8") as file:

    file.write("Performance Dashboard Files\n")
    file.write("===========================\n\n")

    file.write("1. classwise_metrics.csv\n")
    file.write("   Contains IoU, Dice, Precision, and Recall for each class.\n\n")

    file.write("2. final_performance_summary.txt\n")
    file.write("   Contains final test metrics in text format.\n\n")

    file.write("3. classwise_iou_dice_graph.png\n")
    file.write("   Shows IoU and Dice Score for each class.\n\n")

    file.write("4. confusion_matrix.png\n")
    file.write("   Pixel-wise confusion matrix.\n\n")

    file.write("5. normalized_confusion_matrix.png\n")
    file.write("   Normalized pixel-wise confusion matrix.\n\n")

    file.write("6. final_summary_metrics_graph.png\n")
    file.write("   Shows Pixel Accuracy, Mean Weed IoU, and Mean Weed Dice.\n\n")

    file.write("7. experiment_comparison_graph.png\n")
    file.write("   Compares Weighted CE, CE + Dice, and Augmented Early Stopping model.\n\n")

    file.write("8. inference_speed_graph.png\n")
    file.write("   Shows FPS improvement with different batch sizes.\n")

print("Saved dashboard README:")
print(dashboard_readme_path)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n==============================")
print("PERFORMANCE DASHBOARD COMPLETE")
print("==============================")

print("Dashboard folder:")
print(OUTPUT_FOLDER)

print("\nFiles created:")
print("- classwise_metrics.csv")
print("- final_performance_summary.txt")
print("- classwise_iou_dice_graph.png")
print("- confusion_matrix.png")
print("- normalized_confusion_matrix.png")
print("- final_summary_metrics_graph.png")
print("- experiment_comparison_graph.png")
print("- inference_speed_graph.png")
print("- README_dashboard.txt")