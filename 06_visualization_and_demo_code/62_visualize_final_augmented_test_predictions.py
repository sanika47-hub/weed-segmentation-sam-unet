import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from final_dataset_class_safe import WeedSegmentationDataset
from a48_unet_model import UNet

# TEST DATASET PATHS

TEST_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\images"

TEST_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\masks"

# FINAL BEST MODEL PATH

MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model.pth"

# OUTPUT FOLDER

OUTPUT_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\final_test_visual_results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# SETTINGS

IMAGE_SIZE = 256
NUM_CLASSES = 4
NUM_SAMPLES = 12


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

print("Test samples:", len(test_dataset))

# LOAD FINAL BEST MODEL

model = UNet(
    in_channels=3,
    out_channels=NUM_CLASSES
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model = model.to(device)

model.eval()

print("Final augmented early-stopping model loaded successfully")

# COLOR FUNCTION FOR MASKS

def colorize_mask(mask):

    color_mask = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8
    )

    # Background = black
    color_mask[mask == 0] = [0, 0, 0]

    # Carpetweed = red
    color_mask[mask == 1] = [255, 0, 0]

    # Morningglory = green
    color_mask[mask == 2] = [0, 255, 0]

    # Palmer Amaranth = blue
    color_mask[mask == 3] = [0, 0, 255]

    return color_mask

# OVERLAY FUNCTION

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

# VISUALIZE AND SAVE RESULTS

for index in range(NUM_SAMPLES):

    image, true_mask = test_dataset[index]

    input_image = image.unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(input_image)

        predicted_mask = torch.argmax(
            output,
            dim=1
        )

    # Convert tensors to numpy

    image_np = image.permute(1, 2, 0).cpu().numpy()

    image_np = (image_np * 255).astype(np.uint8)

    true_mask_np = true_mask.cpu().numpy()

    predicted_mask_np = predicted_mask.squeeze(0).cpu().numpy()

    true_color_mask = colorize_mask(true_mask_np)

    predicted_color_mask = colorize_mask(predicted_mask_np)

    predicted_overlay = create_overlay(
        image=image_np,
        mask=predicted_mask_np,
        alpha=0.45
    )

    print("\nSample:", index)
    print("True mask values:", np.unique(true_mask_np))
    print("Predicted mask values:", np.unique(predicted_mask_np))

    # CREATE FIGURE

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

    plt.suptitle(
        "Final U-Net Test Prediction - Sample " + str(index),
        fontsize=14
    )

    plt.tight_layout()

    save_path = os.path.join(
        OUTPUT_FOLDER,
        "test_prediction_sample_" + str(index) + ".png"
    )

    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", save_path)

# PRINT LEGEND

print("\n==============================")
print("COLOR LEGEND")
print("==============================")
print("Black  = Background")
print("Red    = Carpetweed")
print("Green  = Morningglory")
print("Blue   = Palmer Amaranth")

print("\nAll visual results saved in:")
print(OUTPUT_FOLDER)

print("\nFinal visualization complete")