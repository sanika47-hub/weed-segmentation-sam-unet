import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from a46_final_dataset_class import WeedSegmentationDataset
from a48_unet_model import UNet

# DATASET PATHS

TRAIN_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\train\images"

TRAIN_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\train\masks"

# CREATE DATASET

train_dataset = WeedSegmentationDataset(
    image_folder=TRAIN_IMAGE_FOLDER,
    mask_folder=TRAIN_MASK_FOLDER,
    image_size=256
)

# CREATE DATALOADER

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True
)

# DEVICE

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

# CREATE MODEL

model = UNet(
    in_channels=3,
    out_channels=4
)

model = model.to(device)

# LOSS FUNCTION

criterion = nn.CrossEntropyLoss()

# LOAD ONE BATCH

images, masks = next(iter(train_loader))

images = images.to(device)
masks = masks.to(device)


print("\nBatch loaded")

print("Images shape:", images.shape)
print("Masks shape:", masks.shape)

print("Images dtype:", images.dtype)
print("Masks dtype:", masks.dtype)

print("Mask unique values:", torch.unique(masks))

# FORWARD PASS

outputs = model(images)

print("\nForward pass done")

print("Outputs shape:", outputs.shape)
print("Outputs dtype:", outputs.dtype)

# CALCULATE LOSS

loss = criterion(outputs, masks)

print("\nLoss calculated successfully")

print("Loss value:", loss.item())

# BACKWARD PASS TEST

loss.backward()

print("\nBackward pass successful")
print("Loss function is compatible with model output and masks")