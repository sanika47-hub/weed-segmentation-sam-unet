import torch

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

# LOAD ONE BATCH

images, masks = next(iter(train_loader))

print("\nBatch loaded successfully")

print("Images shape:", images.shape)
print("Masks shape:", masks.shape)

print("Images dtype:", images.dtype)
print("Masks dtype:", masks.dtype)

print("Mask unique values:", torch.unique(masks))

# MOVE BATCH TO DEVICE

images = images.to(device)
masks = masks.to(device)

print("\nImages device:", images.device)
print("Masks device:", masks.device)

# FORWARD PASS

outputs = model(images)

print("\nForward pass successful")

print("Output shape:", outputs.shape)
print("Output dtype:", outputs.dtype)
print("Output device:", outputs.device)

# CHECK EXPECTED SHAPE

expected_shape = (
    images.shape[0],
    4,
    256,
    256
)

print("\nExpected output shape:", expected_shape)

if outputs.shape == expected_shape:
    print("Output shape is correct")
else:
    print("Output shape is incorrect")

# CONVERT OUTPUT SCORES TO PREDICTED MASK

predicted_masks = torch.argmax(
    outputs,
    dim=1
)

print("\nPredicted mask shape:", predicted_masks.shape)
print("Predicted mask unique values:", torch.unique(predicted_masks))