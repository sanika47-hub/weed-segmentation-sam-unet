import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# PATHS

IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\images"

MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\generated_masks_5"

# GET FIRST 5 MASK FILES

mask_files = [
    f for f in os.listdir(MASK_FOLDER)
    if f.endswith(".png")
]

mask_files = mask_files[:5]

print("Total masks found:", len(mask_files))

# LOOP THROUGH MASKS

for mask_file in mask_files:

    # MASK PATH
    mask_path = os.path.join(MASK_FOLDER, mask_file)

    # IMAGE PATH
    image_name = os.path.splitext(mask_file)[0] + ".jpg"
    image_path = os.path.join(IMAGE_FOLDER, image_name)

    # READ IMAGE
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # READ MASK
    mask = cv2.imread(mask_path, 0)

    print("\nMask File:", mask_file)
    print("Unique Values:", np.unique(mask))

    # DISPLAY
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(mask, cmap="nipy_spectral")
    plt.title("Generated Mask")
    plt.colorbar()
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(image)
    plt.imshow(mask, cmap="nipy_spectral", alpha=0.5)
    plt.title("Overlay")
    plt.axis("off")

    plt.show()