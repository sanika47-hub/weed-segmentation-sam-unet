import torch
import numpy as np

from torch.utils.data import DataLoader

from a46_final_dataset_class import WeedSegmentationDataset
from a48_unet_model import UNet

# PATHS

VALID_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\images"

VALID_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\masks"

MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_ce_dice_adjusted_model.pth"

# SETTINGS

IMAGE_SIZE = 256
BATCH_SIZE = 4
NUM_CLASSES = 4

# CLASS NAMES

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

# LOAD TRAINED MODEL

model = UNet(
    in_channels=3,
    out_channels=NUM_CLASSES
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model = model.to(device)

model.eval()

print("Model loaded successfully")

# STORAGE FOR METRICS

intersection = torch.zeros(NUM_CLASSES).to(device)
union = torch.zeros(NUM_CLASSES).to(device)

pred_pixels = torch.zeros(NUM_CLASSES).to(device)
true_pixels = torch.zeros(NUM_CLASSES).to(device)

total_correct = 0
total_pixels = 0

# EVALUATION LOOP

with torch.no_grad():

    for images, masks in valid_loader:

        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        # PIXEL ACCURACY

        total_correct += (predictions == masks).sum().item()

        total_pixels += masks.numel()

        # CLASS-WISE METRICS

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

# CALCULATE FINAL METRICS

epsilon = 1e-7

iou_scores = intersection / (union + epsilon)

dice_scores = (2 * intersection) / (
    pred_pixels + true_pixels + epsilon
)

pixel_accuracy = total_correct / total_pixels

# PRINT RESULTS

print("\n==============================")
print("VALIDATION METRICS")
print("==============================")

print("\nPixel Accuracy:", pixel_accuracy)

print("\nClass-wise Results:")

for class_id in range(NUM_CLASSES):

    print("\nClass:", class_id, "-", CLASS_NAMES[class_id])

    print("True Pixels:", int(true_pixels[class_id].item()))
    print("Predicted Pixels:", int(pred_pixels[class_id].item()))

    print("IoU:", iou_scores[class_id].item())
    print("Dice:", dice_scores[class_id].item())

# MEAN WEED METRICS

weed_iou = iou_scores[1:]
weed_dice = dice_scores[1:]

mean_weed_iou = weed_iou.mean().item()
mean_weed_dice = weed_dice.mean().item()

print("\n==============================")
print("MEAN WEED METRICS")
print("==============================")

print("Mean Weed IoU:", mean_weed_iou)
print("Mean Weed Dice:", mean_weed_dice)

print("\nEvaluation complete")