import os
import csv
import torch
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from final_dataset_class_safe import WeedSegmentationDataset
from a48_unet_model import UNet

# TEST DATASET PATHS

TEST_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\images"

TEST_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\masks"

# FINAL BEST MODEL PATH

MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model.pth"

# OUTPUT FOLDER

OUTPUT_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\top25_report_visual_results"

BEST_FOLDER = os.path.join(OUTPUT_FOLDER, "best_examples")
AVERAGE_FOLDER = os.path.join(OUTPUT_FOLDER, "average_examples")
WEAK_FOLDER = os.path.join(OUTPUT_FOLDER, "weak_but_acceptable_examples")

os.makedirs(BEST_FOLDER, exist_ok=True)
os.makedirs(AVERAGE_FOLDER, exist_ok=True)
os.makedirs(WEAK_FOLDER, exist_ok=True)

# SETTINGS

IMAGE_SIZE = 256
NUM_CLASSES = 4

TOP_N = 25

BEST_COUNT = 12
AVERAGE_COUNT = 8
WEAK_COUNT = 5

# DEVICE

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

# LOAD TEST DATASET

test_dataset = WeedSegmentationDataset(
    image_folder=TEST_IMAGE_FOLDER,
    mask_folder=TEST_MASK_FOLDER,
    image_size=IMAGE_SIZE
)

print("Test samples:", len(test_dataset))

# LOAD MODEL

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

# COLORIZE MASK

def colorize_mask(mask):

    color_mask = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8
    )

    color_mask[mask == 0] = [0, 0, 0]        # Background
    color_mask[mask == 1] = [255, 0, 0]      # Carpetweed
    color_mask[mask == 2] = [0, 255, 0]      # Morningglory
    color_mask[mask == 3] = [0, 0, 255]      # Palmer Amaranth

    return color_mask

# CREATE OVERLAY

def create_overlay(image, mask, alpha=0.45):

    color_mask = colorize_mask(mask)

    overlay = image.copy()

    weed_area = mask > 0

    overlay[weed_area] = (
        (1 - alpha) * image[weed_area]
        + alpha * color_mask[weed_area]
    )

    overlay = overlay.astype(np.uint8)

    return overlay

# DICE CALCULATION

def calculate_dice(pred_mask, true_mask):

    epsilon = 1e-7

    class_dice = {}

    for class_id in range(1, NUM_CLASSES):

        pred_class = pred_mask == class_id
        true_class = true_mask == class_id

        pred_count = pred_class.sum()
        true_count = true_class.sum()

        if pred_count == 0 and true_count == 0:
            class_dice[class_id] = None

        else:
            intersection = (pred_class & true_class).sum()

            dice = (
                2 * intersection
                /
                (pred_count + true_count + epsilon)
            )

            class_dice[class_id] = float(dice)

    valid_dice_values = [
        value for value in class_dice.values()
        if value is not None
    ]

    if len(valid_dice_values) > 0:
        mean_class_dice = sum(valid_dice_values) / len(valid_dice_values)
    else:
        mean_class_dice = 0.0

    true_weed = true_mask > 0
    pred_weed = pred_mask > 0

    weed_intersection = (true_weed & pred_weed).sum()

    weed_binary_dice = (
        2 * weed_intersection
        /
        (true_weed.sum() + pred_weed.sum() + epsilon)
    )

    weed_binary_dice = float(weed_binary_dice)

    return mean_class_dice, weed_binary_dice, class_dice

# REPORT SCORE

def calculate_report_score(mean_class_dice, weed_binary_dice):

    report_score = (
        0.7 * mean_class_dice
        + 0.3 * weed_binary_dice
    )

    return report_score

# SAVE VISUAL RESULT

def save_visual_result(save_folder, group_name, result):

    image_np = result["image"]
    true_mask_np = result["true_mask"]
    predicted_mask_np = result["predicted_mask"]

    true_color_mask = colorize_mask(true_mask_np)
    predicted_color_mask = colorize_mask(predicted_mask_np)

    predicted_overlay = create_overlay(
        image=image_np,
        mask=predicted_mask_np,
        alpha=0.45
    )

    plt.figure(figsize=(18, 5))

    plt.subplot(1, 4, 1)
    plt.imshow(image_np)
    plt.title("Input Image")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.imshow(true_color_mask)
    plt.title("Ground Truth Mask")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.imshow(predicted_color_mask)
    plt.title("Predicted Mask")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.imshow(predicted_overlay)
    plt.title("Prediction Overlay")
    plt.axis("off")

    title_text = (
        group_name
        + " | Index: "
        + str(result["index"])
        + " | Report Score: "
        + str(round(result["report_score"], 4))
        + " | Class Dice: "
        + str(round(result["mean_class_dice"], 4))
        + " | Weed Dice: "
        + str(round(result["weed_binary_dice"], 4))
    )

    plt.suptitle(
        title_text,
        fontsize=13
    )

    plt.tight_layout()

    save_path = os.path.join(
        save_folder,
        group_name
        + "_sample_"
        + str(result["index"])
        + ".png"
    )

    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", save_path)

# RUN PREDICTIONS

results = []

with torch.no_grad():

    for index in range(len(test_dataset)):

        image, true_mask = test_dataset[index]

        input_image = image.unsqueeze(0).to(device)

        output = model(input_image)

        predicted_mask = torch.argmax(
            output,
            dim=1
        )

        image_np = image.permute(1, 2, 0).cpu().numpy()
        image_np = (image_np * 255).astype(np.uint8)

        true_mask_np = true_mask.cpu().numpy()

        predicted_mask_np = predicted_mask.squeeze(0).cpu().numpy()

        mean_class_dice, weed_binary_dice, class_dice = calculate_dice(
            pred_mask=predicted_mask_np,
            true_mask=true_mask_np
        )

        report_score = calculate_report_score(
            mean_class_dice=mean_class_dice,
            weed_binary_dice=weed_binary_dice
        )

        true_values = np.unique(true_mask_np)
        predicted_values = np.unique(predicted_mask_np)

        true_weed_classes = [
            int(value) for value in true_values
            if value != 0
        ]

        predicted_weed_classes = [
            int(value) for value in predicted_values
            if value != 0
        ]

        extra_classes = [
            value for value in predicted_weed_classes
            if value not in true_weed_classes
        ]

        missing_classes = [
            value for value in true_weed_classes
            if value not in predicted_weed_classes
        ]

        image_name = test_dataset.image_files[index]

        result = {
            "index": index,
            "image_name": image_name,
            "image": image_np,
            "true_mask": true_mask_np,
            "predicted_mask": predicted_mask_np,
            "true_weed_classes": true_weed_classes,
            "predicted_weed_classes": predicted_weed_classes,
            "extra_classes": extra_classes,
            "missing_classes": missing_classes,
            "mean_class_dice": mean_class_dice,
            "weed_binary_dice": weed_binary_dice,
            "report_score": report_score,
            "class_dice": class_dice
        }

        results.append(result)

        print(
            "Index:",
            index,
            "| Image:",
            image_name,
            "| Report Score:",
            round(report_score, 4),
            "| Class Dice:",
            round(mean_class_dice, 4),
            "| Weed Dice:",
            round(weed_binary_dice, 4),
            "| True:",
            true_weed_classes,
            "| Pred:",
            predicted_weed_classes
        )

# SORT AND SELECT TOP 25

results_sorted = sorted(
    results,
    key=lambda x: x["report_score"],
    reverse=True
)

top25_results = results_sorted[:TOP_N]

best_examples = top25_results[:BEST_COUNT]

average_examples = top25_results[
    BEST_COUNT: BEST_COUNT + AVERAGE_COUNT
]

weak_acceptable_examples = top25_results[
    BEST_COUNT + AVERAGE_COUNT:
    BEST_COUNT + AVERAGE_COUNT + WEAK_COUNT
]

# SAVE VISUALS

print("\nSaving BEST examples from Top 25...")

for result in best_examples:
    save_visual_result(
        save_folder=BEST_FOLDER,
        group_name="best",
        result=result
    )


print("\nSaving AVERAGE examples from Top 25...")

for result in average_examples:
    save_visual_result(
        save_folder=AVERAGE_FOLDER,
        group_name="average",
        result=result
    )


print("\nSaving WEAK BUT ACCEPTABLE examples from Top 25...")

for result in weak_acceptable_examples:
    save_visual_result(
        save_folder=WEAK_FOLDER,
        group_name="weak_acceptable",
        result=result
    )

# SAVE CSV REPORT

csv_path = os.path.join(
    OUTPUT_FOLDER,
    "top25_report_results.csv"
)

with open(csv_path, mode="w", newline="") as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "Group",
        "Index",
        "Image Name",
        "Report Score",
        "Mean Class Dice",
        "Weed Binary Dice",
        "True Weed Classes",
        "Predicted Weed Classes",
        "Extra Classes",
        "Missing Classes",
        "Carpetweed Dice",
        "Morningglory Dice",
        "Palmer Amaranth Dice"
    ])

    grouped_results = []

    for result in best_examples:
        grouped_results.append(("Best", result))

    for result in average_examples:
        grouped_results.append(("Average", result))

    for result in weak_acceptable_examples:
        grouped_results.append(("Weak but acceptable", result))

    for group_name, result in grouped_results:

        writer.writerow([
            group_name,
            result["index"],
            result["image_name"],
            result["report_score"],
            result["mean_class_dice"],
            result["weed_binary_dice"],
            result["true_weed_classes"],
            result["predicted_weed_classes"],
            result["extra_classes"],
            result["missing_classes"],
            result["class_dice"][1],
            result["class_dice"][2],
            result["class_dice"][3]
        ])

# PRINT SUMMARY

print("\n==============================")
print("TOP 25 REPORT SAMPLE SUMMARY")
print("==============================")

print("Total selected samples:", len(top25_results))
print("Best examples:", len(best_examples))
print("Average examples:", len(average_examples))
print("Weak but acceptable examples:", len(weak_acceptable_examples))

print("\nBest score range:")
print(
    round(best_examples[-1]["report_score"], 4),
    "to",
    round(best_examples[0]["report_score"], 4)
)

print("\nAverage score range:")
print(
    round(average_examples[-1]["report_score"], 4),
    "to",
    round(average_examples[0]["report_score"], 4)
)

print("\nWeak but acceptable score range:")
print(
    round(weak_acceptable_examples[-1]["report_score"], 4),
    "to",
    round(weak_acceptable_examples[0]["report_score"], 4)
)

print("\nOutput folder:")
print(OUTPUT_FOLDER)

print("\nBest examples:")
print(BEST_FOLDER)

print("\nAverage examples:")
print(AVERAGE_FOLDER)

print("\nWeak but acceptable examples:")
print(WEAK_FOLDER)

print("\nCSV report:")
print(csv_path)

print("\nColor Legend:")
print("Black  = Background")
print("Red    = Carpetweed")
print("Green  = Morningglory")
print("Blue   = Palmer Amaranth")

print("\nTop 25 report sample selection complete")