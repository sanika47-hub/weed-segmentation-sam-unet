import os
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader

from a46_final_dataset_class import WeedSegmentationDataset
from a48_unet_model import UNet

# DATASET PATHS

TRAIN_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\train\images"
TRAIN_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\train\masks"

VALID_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\images"
VALID_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\masks"

# TRAINING SETTINGS

IMAGE_SIZE = 256
BATCH_SIZE = 4
NUM_CLASSES = 4
NUM_EPOCHS = 3
LEARNING_RATE = 1e-4

# SAVE MODEL PATH

MODEL_SAVE_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_model.pth"

# DEVICE

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

# CREATE DATASETS

train_dataset = WeedSegmentationDataset(
    image_folder=TRAIN_IMAGE_FOLDER,
    mask_folder=TRAIN_MASK_FOLDER,
    image_size=IMAGE_SIZE
)

valid_dataset = WeedSegmentationDataset(
    image_folder=VALID_IMAGE_FOLDER,
    mask_folder=VALID_MASK_FOLDER,
    image_size=IMAGE_SIZE
)

# CREATE DATALOADERS

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


print("Training samples:", len(train_dataset))
print("Validation samples:", len(valid_dataset))

# CREATE MODEL

model = UNet(
    in_channels=3,
    out_channels=NUM_CLASSES
)

model = model.to(device)

# LOSS FUNCTION AND OPTIMIZER

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# TRAINING FUNCTION

def train_one_epoch(model, train_loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0

    for batch_index, (images, masks) in enumerate(train_loader):

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, masks)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        if (batch_index + 1) % 20 == 0:
            print(
                "Batch",
                batch_index + 1,
                "/",
                len(train_loader),
                "Loss:",
                loss.item()
            )

    epoch_loss = running_loss / len(train_loader)

    return epoch_loss

# VALIDATION FUNCTION

def validate_one_epoch(model, valid_loader, criterion, device):

    model.eval()

    running_loss = 0.0

    with torch.no_grad():

        for images, masks in valid_loader:

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            loss = criterion(outputs, masks)

            running_loss += loss.item()

    epoch_loss = running_loss / len(valid_loader)

    return epoch_loss

# MAIN TRAINING LOOP

best_valid_loss = float("inf")

for epoch in range(NUM_EPOCHS):

    print("\nEpoch", epoch + 1, "/", NUM_EPOCHS)
    print("-" * 40)

    train_loss = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device
    )

    valid_loss = validate_one_epoch(
        model,
        valid_loader,
        criterion,
        device
    )

    print("Training Loss:", train_loss)
    print("Validation Loss:", valid_loss)

    if valid_loss < best_valid_loss:

        best_valid_loss = valid_loss

        torch.save(
            model.state_dict(),
            MODEL_SAVE_PATH
        )

        print("Best model saved")


print("\nTraining complete")
print("Best validation loss:", best_valid_loss)
print("Model saved at:", MODEL_SAVE_PATH)