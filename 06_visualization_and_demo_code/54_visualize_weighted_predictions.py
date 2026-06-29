import torch
import numpy as np
import matplotlib.pyplot as plt

from a46_final_dataset_class import WeedSegmentationDataset
from a48_unet_model import UNet

# PATHS

VALID_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\images"

VALID_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\masks"

MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_weighted_model.pth"

# SETTINGS

IMAGE_SIZE = 256
NUM_CLASSES = 4
NUM_SAMPLES = 6

# DEVICE

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

# LOAD VALIDATION DATASET

valid_dataset = WeedSegmentationDataset(
    image_folder=VALID_IMAGE_FOLDER,
    mask_folder=VALID_MASK_FOLDER,
    image_size=IMAGE_SIZE
)

print("Validation samples:", len(valid_dataset))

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

print("Weighted model loaded successfully")

# VISUALIZE MULTIPLE SAMPLES

for index in range(NUM_SAMPLES):

    image, true_mask = valid_dataset[index]

    input_image = image.unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(input_image)

        predicted_mask = torch.argmax(
            output,
            dim=1
        )

    image_np = image.permute(1, 2, 0).cpu().numpy()

    true_mask_np = true_mask.cpu().numpy()

    predicted_mask_np = predicted_mask.squeeze(0).cpu().numpy()

    print("\nSample:", index)
    print("True mask values:", np.unique(true_mask_np))
    print("Predicted mask values:", np.unique(predicted_mask_np))

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image_np)
    plt.title("Input Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(
        true_mask_np,
        cmap="nipy_spectral",
        vmin=0,
        vmax=3
    )
    plt.title("Ground Truth Mask")
    plt.colorbar()
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(
        predicted_mask_np,
        cmap="nipy_spectral",
        vmin=0,
        vmax=3
    )
    plt.title("Predicted Mask")
    plt.colorbar()
    plt.axis("off")

    plt.tight_layout()
    plt.show()