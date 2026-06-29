import torch

from torch.utils.data import DataLoader

from final_dataset_class_safe import WeedSegmentationDataset
from a48_unet_model import UNet

# TEST DATASET PATHS

TEST_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\images"

TEST_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\masks"

# BEST MODEL PATH

MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model.pth"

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

# LOAD TEST DATASET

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
print("Test batches:", len(test_loader))

# LOAD BEST MODEL

model = UNet(
    in_channels=3,
    out_channels=NUM_CLASSES
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model = model.to(device)

model.eval()

print("Best model loaded successfully")

# STORAGE FOR METRICS

intersection = torch.zeros(NUM_CLASSES).to(device)
union = torch.zeros(NUM_CLASSES).to(device)

pred_pixels = torch.zeros(NUM_CLASSES).to(device)
true_pixels = torch.zeros(NUM_CLASSES).to(device)

total_correct = 0
total_pixels = 0

# TEST EVALUATION LOOP

with torch.no_grad():

    for images, masks in test_loader:

        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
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


# CALCULATE FINAL METRICS

epsilon = 1e-7

iou_scores = intersection / (union + epsilon)

dice_scores = (2 * intersection) / (
    pred_pixels + true_pixels + epsilon
)

pixel_accuracy = total_correct / total_pixels

# PRINT TEST RESULTS

print("\n==============================")
print("FINAL TEST METRICS")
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
print("FINAL MEAN WEED METRICS")
print("==============================")

print("Mean Weed IoU:", mean_weed_iou)
print("Mean Weed Dice:", mean_weed_dice)

print("\nFinal test evaluation complete")
