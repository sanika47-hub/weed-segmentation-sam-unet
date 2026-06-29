import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader

from final_dataset_class_safe import WeedSegmentationDataset
from a48_unet_model import UNet

# DATASET PATHS

TRAIN_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\train\images"
TRAIN_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\train\masks"

VALID_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\images"
VALID_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\valid\masks"

# TRAINING SETTINGS

IMAGE_SIZE = 256
BATCH_SIZE = 2
NUM_CLASSES = 4
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4

# SAVE MODEL PATH

MODEL_SAVE_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_ce_dice_adjusted_model.pth"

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
    shuffle=True,
    num_workers=0
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


print("Training samples:", len(train_dataset))
print("Validation samples:", len(valid_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(valid_loader))

# CREATE MODEL

model = UNet(
    in_channels=3,
    out_channels=NUM_CLASSES
)

model = model.to(device)

# DICE LOSS FUNCTION

class DiceLoss(nn.Module):

    def __init__(self, num_classes, smooth=1e-6):

        super().__init__()

        self.num_classes = num_classes

        self.smooth = smooth


    def forward(self, outputs, masks):

        # outputs shape: [batch, classes, height, width]
        # masks shape:   [batch, height, width]

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        masks_one_hot = torch.nn.functional.one_hot(
            masks,
            num_classes=self.num_classes
        )

        # one_hot gives: [batch, height, width, classes]
        # We convert it to: [batch, classes, height, width]

        masks_one_hot = masks_one_hot.permute(
            0,
            3,
            1,
            2
        ).float()

        intersection = torch.sum(
            probabilities * masks_one_hot,
            dim=(0, 2, 3)
        )

        predicted_sum = torch.sum(
            probabilities,
            dim=(0, 2, 3)
        )

        target_sum = torch.sum(
            masks_one_hot,
            dim=(0, 2, 3)
        )

        dice_score = (
            (2 * intersection + self.smooth)
            /
            (predicted_sum + target_sum + self.smooth)
        )

        dice_loss = 1 - dice_score

        return dice_loss.mean()

# COMBINED LOSS FUNCTION

class CombinedLoss(nn.Module):

    def __init__(self, num_classes, ce_weight=None):

        super().__init__()

        self.cross_entropy = nn.CrossEntropyLoss(
            weight=ce_weight
        )

        self.dice_loss = DiceLoss(
            num_classes=num_classes
        )


    def forward(self, outputs, masks):

        ce = self.cross_entropy(outputs, masks)

        dice = self.dice_loss(outputs, masks)

        total_loss = ce + dice

        return total_loss, ce, dice

# LOSS FUNCTION
# Class meaning:
# 0 = background
# 1 = carpetweed
# 2 = morningglory
# 3 = palmer_amaranth

# Previous result:
# carpetweed was overpredicted,
# morningglory was underpredicted.
#
# So we use softer weights.

class_weights = torch.tensor(
    [0.2, 1.5, 1.0, 1.6],
    dtype=torch.float32
).to(device)

criterion = CombinedLoss(
    num_classes=NUM_CLASSES,
    ce_weight=class_weights
)

print("Class weights:", class_weights)

# OPTIMIZER

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# TRAINING FUNCTION

def train_one_epoch(model, train_loader, criterion, optimizer, device):

    model.train()

    running_total_loss = 0.0
    running_ce_loss = 0.0
    running_dice_loss = 0.0

    for batch_index, (images, masks) in enumerate(train_loader):

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        total_loss, ce_loss, dice_loss = criterion(
            outputs,
            masks
        )

        total_loss.backward()

        optimizer.step()

        running_total_loss += total_loss.item()
        running_ce_loss += ce_loss.item()
        running_dice_loss += dice_loss.item()

        if (batch_index + 1) % 20 == 0:
            print(
                "Batch",
                batch_index + 1,
                "/",
                len(train_loader),
                "Total Loss:",
                total_loss.item(),
                "CE:",
                ce_loss.item(),
                "Dice:",
                dice_loss.item()
            )

    epoch_total_loss = running_total_loss / len(train_loader)
    epoch_ce_loss = running_ce_loss / len(train_loader)
    epoch_dice_loss = running_dice_loss / len(train_loader)

    return epoch_total_loss, epoch_ce_loss, epoch_dice_loss

# VALIDATION FUNCTION

def validate_one_epoch(model, valid_loader, criterion, device):

    model.eval()

    running_total_loss = 0.0
    running_ce_loss = 0.0
    running_dice_loss = 0.0

    with torch.no_grad():

        for images, masks in valid_loader:

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            total_loss, ce_loss, dice_loss = criterion(
                outputs,
                masks
            )

            running_total_loss += total_loss.item()
            running_ce_loss += ce_loss.item()
            running_dice_loss += dice_loss.item()

    epoch_total_loss = running_total_loss / len(valid_loader)
    epoch_ce_loss = running_ce_loss / len(valid_loader)
    epoch_dice_loss = running_dice_loss / len(valid_loader)

    return epoch_total_loss, epoch_ce_loss, epoch_dice_loss

# MAIN TRAINING LOOP

best_valid_loss = float("inf")

for epoch in range(NUM_EPOCHS):

    print("\nEpoch", epoch + 1, "/", NUM_EPOCHS)
    print("-" * 40)

    train_total_loss, train_ce_loss, train_dice_loss = train_one_epoch(
        model=model,
        train_loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device
    )

    valid_total_loss, valid_ce_loss, valid_dice_loss = validate_one_epoch(
        model=model,
        valid_loader=valid_loader,
        criterion=criterion,
        device=device
    )

    print("\nTraining Total Loss:", train_total_loss)
    print("Training CE Loss:", train_ce_loss)
    print("Training Dice Loss:", train_dice_loss)

    print("\nValidation Total Loss:", valid_total_loss)
    print("Validation CE Loss:", valid_ce_loss)
    print("Validation Dice Loss:", valid_dice_loss)

    if valid_total_loss < best_valid_loss:

        best_valid_loss = valid_total_loss

        torch.save(
            model.state_dict(),
            MODEL_SAVE_PATH
        )

        print("Best CE + Dice model saved")

# FINAL SUMMARY

print("\nCE + Dice training complete")
print("Best validation loss:", best_valid_loss)
print("Model saved at:", MODEL_SAVE_PATH)