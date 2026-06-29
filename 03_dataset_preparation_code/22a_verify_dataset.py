import os
import cv2
import torch
import matplotlib.pyplot as plt

from torch.utils.data import Dataset
from torch.utils.data import DataLoader


class WeedDataset(Dataset):

    def __init__(self, image_dir, mask_dir):

        self.image_dir = image_dir
        self.mask_dir = mask_dir

        self.images = os.listdir(image_dir)

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        image_name = self.images[index]

        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        mask_name = image_name.replace(
            ".jpg",
            ".png"
        )

        mask_path = os.path.join(
            self.mask_dir,
            mask_name
        )

        image = cv2.imread(image_path)

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        mask = cv2.imread(
            mask_path,
            0
        )

        image = cv2.resize(
            image,
            (256, 256)
        )

        mask = cv2.resize(
            mask,
            (256, 256),
            interpolation=cv2.INTER_NEAREST
        )

        image = image / 255.0

        image = torch.tensor(
            image,
            dtype=torch.float32
        )

        image = image.permute(
            2,
            0,
            1
        )

        mask = torch.tensor(
            mask,
            dtype=torch.long
        )

        return image, mask


dataset = WeedDataset(
    image_dir="Dataset/Train/images",
    mask_dir="Dataset/Train/masks"
)

print("Total Images :", len(dataset))

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

for images, masks in loader:

    print("\nImage Shape :", images.shape)
    print("Mask Shape :", masks.shape)

    print("\nImage Data Type :", images.dtype)
    print("Mask Data Type :", masks.dtype)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)

    plt.imshow(
        images[0].permute(1, 2, 0)
    )

    plt.title("Image")

    plt.subplot(1, 2, 2)

    plt.imshow(
        masks[0],
        cmap="nipy_spectral"
    )

    plt.title("Mask")

    plt.colorbar()

    plt.show()

    break