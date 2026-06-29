import torch
import itertools

from torch.utils.data import DataLoader

from final_dataset_class_safe import WeedSegmentationDataset
from a48_unet_model import UNet

# VALIDATION DATASET PATHS

VALID_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\images"

VALID_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\masks"

# BEST MODEL PATH

MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_ce_dice_model.pth"

# SETTINGS

IMAGE_SIZE = 256
BATCH_SIZE = 4
NUM_CLASSES = 4


CLASS_NAMES = {
    0: "Background",
    1: "Carpetweed",
    2: "Morningglory",
    3: "Palmer Amaranth"
}

# DEVICE

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

# LOAD VALIDATION DATASET

valid_dataset = WeedSegmentationDataset(
    image_folder=VALID_IMAGE_FOLDER,
    mask_folder=VALID_MASK_FOLDER,
    image_size=IMAGE_SIZE
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Validation samples:", len(valid_dataset))
print("Validation batches:", len(valid_loader))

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

print("Best CE + Dice model loaded successfully")

# CACHE MODEL OUTPUTS
# We run the model only once.
# Then we test many class-bias combinations on stored outputs.
# This avoids retraining and saves time.

cached_outputs = []
cached_masks = []

print("\nCaching validation outputs...")

with torch.no_grad():

    for images, masks in valid_loader:

        images = images.to(device)

        outputs = model(images)

        cached_outputs.append(outputs.cpu())
        cached_masks.append(masks.cpu())

print("Validation outputs cached successfully")

# METRIC FUNCTION

def calculate_metrics_with_bias(bias_values):

    bias = torch.tensor(
        bias_values,
        dtype=torch.float32
    ).view(1, NUM_CLASSES, 1, 1)

    intersection = torch.zeros(NUM_CLASSES)
    union = torch.zeros(NUM_CLASSES)

    pred_pixels = torch.zeros(NUM_CLASSES)
    true_pixels = torch.zeros(NUM_CLASSES)

    total_correct = 0
    total_pixels = 0

    for outputs, masks in zip(cached_outputs, cached_masks):

        adjusted_outputs = outputs + bias

        predictions = torch.argmax(
            adjusted_outputs,
            dim=1
        )

        total_correct += (predictions == masks).sum().item()
        total_pixels += masks.numel()

        for class_id in range(NUM_CLASSES):

            pred_class = predictions == class_id
            true_class = masks == class_id

            inter = (pred_class & true_class).sum()
            uni = (pred_class | true_class).sum()

            pred_count = pred_class.sum()
            true_count = true_class.sum()

            intersection[class_id] += inter
            union[class_id] += uni

            pred_pixels[class_id] += pred_count
            true_pixels[class_id] += true_count

    epsilon = 1e-7

    iou_scores = intersection / (union + epsilon)

    dice_scores = (2 * intersection) / (
        pred_pixels + true_pixels + epsilon
    )

    pixel_accuracy = total_correct / total_pixels

    mean_weed_iou = iou_scores[1:].mean().item()
    mean_weed_dice = dice_scores[1:].mean().item()

    return {
        "pixel_accuracy": pixel_accuracy,
        "iou_scores": iou_scores,
        "dice_scores": dice_scores,
        "mean_weed_iou": mean_weed_iou,
        "mean_weed_dice": mean_weed_dice,
        "pred_pixels": pred_pixels,
        "true_pixels": true_pixels
    }

# BIAS SEARCH SPACE
# Bias meaning:
#
# Positive bias  = model becomes more likely to predict that class
# Negative bias  = model becomes less likely to predict that class
#
# Current problem:
# Carpetweed      = underpredicted
# Morningglory    = overpredicted
# Palmer Amaranth = somewhat under/medium
#
# So:
# Carpetweed bias goes positive
# Morningglory bias goes negative or small
# Palmer bias is tested carefully

background_bias_values = [0.0]

carpetweed_bias_values = [
    0.0,
    0.25,
    0.50,
    0.75,
    1.00,
    1.25,
    1.50
]

morningglory_bias_values = [
    -1.00,
    -0.75,
    -0.50,
    -0.25,
    0.00
]

palmer_bias_values = [
    -0.25,
    0.00,
    0.25,
    0.50,
    0.75,
    1.00
]

# GRID SEARCH

best_result = None
all_results = []

total_combinations = (
    len(background_bias_values)
    * len(carpetweed_bias_values)
    * len(morningglory_bias_values)
    * len(palmer_bias_values)
)

print("\nTotal bias combinations:", total_combinations)
print("Starting bias calibration...")

combination_count = 0

for bg_bias, c_bias, m_bias, p_bias in itertools.product(
    background_bias_values,
    carpetweed_bias_values,
    morningglory_bias_values,
    palmer_bias_values
):

    combination_count += 1

    bias_values = [
        bg_bias,
        c_bias,
        m_bias,
        p_bias
    ]

    metrics = calculate_metrics_with_bias(
        bias_values=bias_values
    )

    result = {
        "bias_values": bias_values,
        "pixel_accuracy": metrics["pixel_accuracy"],
        "mean_weed_iou": metrics["mean_weed_iou"],
        "mean_weed_dice": metrics["mean_weed_dice"],
        "iou_scores": metrics["iou_scores"],
        "dice_scores": metrics["dice_scores"],
        "pred_pixels": metrics["pred_pixels"],
        "true_pixels": metrics["true_pixels"]
    }

    all_results.append(result)

    if best_result is None:
        best_result = result

    else:
        better_dice = result["mean_weed_dice"] > best_result["mean_weed_dice"]

        same_dice_better_iou = (
            result["mean_weed_dice"] == best_result["mean_weed_dice"]
            and result["mean_weed_iou"] > best_result["mean_weed_iou"]
        )

        if better_dice or same_dice_better_iou:
            best_result = result

    if combination_count % 25 == 0:
        print(
            "Checked",
            combination_count,
            "/",
            total_combinations,
            "Best Mean Weed Dice:",
            best_result["mean_weed_dice"]
        )

# SORT AND PRINT TOP RESULTS

all_results = sorted(
    all_results,
    key=lambda x: x["mean_weed_dice"],
    reverse=True
)

print("\n==============================")
print("TOP 10 BIAS RESULTS")
print("==============================")

for rank, result in enumerate(all_results[:10], start=1):

    print("\nRank:", rank)
    print("Bias [BG, Carpetweed, Morningglory, Palmer]:", result["bias_values"])
    print("Pixel Accuracy:", result["pixel_accuracy"])
    print("Mean Weed IoU:", result["mean_weed_iou"])
    print("Mean Weed Dice:", result["mean_weed_dice"])

# PRINT BEST RESULT IN DETAIL

print("\n==============================")
print("BEST VALIDATION BIAS")
print("==============================")

print("Best Bias [BG, Carpetweed, Morningglory, Palmer]:", best_result["bias_values"])
print("Pixel Accuracy:", best_result["pixel_accuracy"])
print("Mean Weed IoU:", best_result["mean_weed_iou"])
print("Mean Weed Dice:", best_result["mean_weed_dice"])

print("\nClass-wise Results:")

for class_id in range(NUM_CLASSES):

    print("\nClass:", class_id, "-", CLASS_NAMES[class_id])

    print("True Pixels:", int(best_result["true_pixels"][class_id].item()))
    print("Predicted Pixels:", int(best_result["pred_pixels"][class_id].item()))

    print("IoU:", best_result["iou_scores"][class_id].item())
    print("Dice:", best_result["dice_scores"][class_id].item())

# SAVE BEST BIAS TO TEXT FILE

OUTPUT_FILE = "best_class_bias_validation.txt"

with open(OUTPUT_FILE, "w") as file:

    file.write("Best validation class bias\n")
    file.write("Format: [Background, Carpetweed, Morningglory, Palmer Amaranth]\n")
    file.write(str(best_result["bias_values"]) + "\n\n")

    file.write("Pixel Accuracy: " + str(best_result["pixel_accuracy"]) + "\n")
    file.write("Mean Weed IoU: " + str(best_result["mean_weed_iou"]) + "\n")
    file.write("Mean Weed Dice: " + str(best_result["mean_weed_dice"]) + "\n")

print("\nBest bias saved to:", OUTPUT_FILE)
print("\nClass-bias calibration complete")