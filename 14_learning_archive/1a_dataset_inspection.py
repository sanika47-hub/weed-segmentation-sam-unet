import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# paths
image_folder = r"C:\Users\Admin\Desktop\Weed detection sk\Dataset\Train\images"
mask_folder = r"C:\Users\Admin\Desktop\Weed detection sk\Dataset\Train\masks"

# file lists
image_files = sorted(os.listdir(image_folder))
mask_files = sorted(os.listdir(mask_folder))

print("Total images:", len(image_files))
print("Total masks:", len(mask_files))

# first image
image_name = image_files[3]

# image path
image_path = os.path.join(image_folder, image_name)

# corresponding mask path
mask_name = os.path.splitext(image_name)[0] + ".png"
mask_path = os.path.join(mask_folder, mask_name)

print("Image path:", image_path)
print("Mask path :", mask_path)

# read image
image = cv2.imread(image_path)

if image is None:
    print("Error loading image")
    exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# read mask
mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

if mask is None:
    print("Error loading mask")
    exit()

# print information
print("Image shape:", image_rgb.shape)
print("Mask shape:", mask.shape)
print("Unique mask values:", np.unique(mask))

# display image
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

# display mask
plt.subplot(1, 2, 2)
plt.imshow(mask, cmap="nipy_spectral")
plt.title("Segmentation Mask")
plt.axis("off")
plt.colorbar()

plt.tight_layout()
plt.show()