import cv2
import numpy as np
import matplotlib.pyplot as plt

# IMAGE PATH

image_path = "Dataset/Train/images/1.jpg"

# MASK PATH

mask_path = "Dataset/Train/masks/1.png"

# READ IMAGE

image = cv2.imread(image_path)

image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

# READ MASK

mask = cv2.imread(
    mask_path,
    0
)

# RESIZE IMAGE

image = cv2.resize(
    image,
    (256,256),
    interpolation=cv2.INTER_LINEAR
)

# RESIZE MASK

mask = cv2.resize(
    mask,
    (256,256),
    interpolation=cv2.INTER_NEAREST
)

# NORMALIZE IMAGE

image = image / 255.0

# PRINT DETAILS

print("Image Shape :", image.shape)

print("Mask Shape :", mask.shape)

print(
    "Unique Mask Values :",
    np.unique(mask)
)

# DISPLAY

plt.figure(figsize=(10,5))

# ORIGINAL IMAGE
plt.subplot(1,2,1)

plt.imshow(image)

plt.title("Processed Image")

# MASK
plt.subplot(1,2,2)

plt.imshow(
    mask,
    cmap="nipy_spectral"
)

plt.title("Processed Mask")

plt.colorbar()

plt.show()