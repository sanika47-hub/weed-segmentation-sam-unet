import torch
from torch.utils.data import DataLoader

from a46_final_dataset_class import WeedSegmentationDataset

# DATASET PATHS

TRAIN_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\train\images"

TRAIN_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\train\masks"


VALID_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\images"

VALID_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\masks"


TEST_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\images"

TEST_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\masks"

# CREATE DATASETS

train_dataset = WeedSegmentationDataset(
    image_folder=TRAIN_IMAGE_FOLDER,
    mask_folder=TRAIN_MASK_FOLDER,
    image_size=256
)

valid_dataset = WeedSegmentationDataset(
    image_folder=VALID_IMAGE_FOLDER,
    mask_folder=VALID_MASK_FOLDER,
    image_size=256
)

test_dataset = WeedSegmentationDataset(
    image_folder=TEST_IMAGE_FOLDER,
    mask_folder=TEST_MASK_FOLDER,
    image_size=256
)

# CREATE DATALOADERS

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=4,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False
)

# PRINT DATASET SIZES

print("Train samples:", len(train_dataset))
print("Valid samples:", len(valid_dataset))
print("Test samples:", len(test_dataset))

# CHECK ONE TRAINING BATCH

images, masks = next(iter(train_loader))

print("\nOne training batch loaded successfully")

print("Images batch shape:", images.shape)
print("Masks batch shape:", masks.shape)

print("Images dtype:", images.dtype)
print("Masks dtype:", masks.dtype)

print("Image min value:", images.min())
print("Image max value:", images.max())

print("Mask unique values:", torch.unique(masks))

# DEVICE CHECK

device = "cuda" if torch.cuda.is_available() else "cpu"

print("\nDevice available:", device)

images = images.to(device)
masks = masks.to(device)

print("Images moved to:", images.device)
print("Masks moved to:", masks.device)