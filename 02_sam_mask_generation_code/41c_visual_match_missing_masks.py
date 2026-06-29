import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# PATHS

IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\images"

MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\generated_masks_all"

# MISSING IMAGES AND EXTRA MASKS

missing_images = [
    "image (413).jpg",
    "image (698).jpg"
]

extra_masks = [
    "image (849).png",
    "image (850).png"
]

# VISUAL CHECK

for image_name in missing_images:

    image_path = os.path.join(IMAGE_FOLDER, image_name)

    image = cv2.imread(image_path)

    if image is None:
        print("Image not found:", image_name)
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    print("\nChecking image:", image_name)

    for mask_name in extra_masks:

        mask_path = os.path.join(MASK_FOLDER, mask_name)

        mask = cv2.imread(mask_path, 0)

        if mask is None:
            print("Mask not found:", mask_name)
            continue

        # Resize mask only if size does not match image
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(
                mask,
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

        print("Trying mask:", mask_name)
        print("Mask unique values:", np.unique(mask))

        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.imshow(image)
        plt.title(image_name)
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(mask, cmap="nipy_spectral")
        plt.title(mask_name)
        plt.colorbar()
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(image)
        plt.imshow(mask, cmap="nipy_spectral", alpha=0.5)
        plt.title("Overlay")
        plt.axis("off")

        plt.show()