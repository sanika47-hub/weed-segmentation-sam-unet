from pathlib import Path
import shutil

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CHANGE ONLY THESE 2 LINES
# ============================================================

SELECTED_SPLIT = "test"

SELECTED_IMAGE_NAME = "image (309).jpg"


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(r"C:\Users\Admin\Desktop\Weed detection sk")

FINAL_DATASET = PROJECT_ROOT / "CottonWeedDet3" / "final_dataset"

IMAGE_PATH = (
    FINAL_DATASET
    / SELECTED_SPLIT
    / "images"
    / SELECTED_IMAGE_NAME
)

MASK_PATH = (
    FINAL_DATASET
    / SELECTED_SPLIT
    / "masks"
    / (Path(SELECTED_IMAGE_NAME).stem + ".png")
)

OUTPUT_FOLDER = PROJECT_ROOT / "sam_first_mask_output"

CLEAN_SCREENSHOTS_FOLDER = (
    PROJECT_ROOT
    / "Weed_Segmentation_CLEAN_FINAL"
    / "screenshots"
)

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
CLEAN_SCREENSHOTS_FOLDER.mkdir(parents=True, exist_ok=True)


# ============================================================
# CHECK FILES
# ============================================================

print("Selected image:")
print(IMAGE_PATH)

print("\nSelected mask:")
print(MASK_PATH)

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        "Selected image not found. Check SELECTED_IMAGE_NAME:\n"
        + str(IMAGE_PATH)
    )

if not MASK_PATH.exists():
    raise FileNotFoundError(
        "Matching mask not found:\n"
        + str(MASK_PATH)
    )


# ============================================================
# READ IMAGE AND MASK
# ============================================================

image_bgr = cv2.imread(str(IMAGE_PATH))

if image_bgr is None:
    raise FileNotFoundError(
        "Could not read image:\n" + str(IMAGE_PATH)
    )

image_rgb = cv2.cvtColor(
    image_bgr,
    cv2.COLOR_BGR2RGB
)

mask = cv2.imread(
    str(MASK_PATH),
    cv2.IMREAD_GRAYSCALE
)

if mask is None:
    raise FileNotFoundError(
        "Could not read mask:\n" + str(MASK_PATH)
    )

print("\nImage shape:", image_rgb.shape)
print("Mask shape:", mask.shape)
print("Unique mask values:", np.unique(mask))


# ============================================================
# CHECK MASK
# ============================================================

weed_pixels = np.where(mask > 0)

if len(weed_pixels[0]) == 0:
    raise ValueError(
        "This selected mask is empty. Choose another image."
    )


# ============================================================
# CREATE BOUNDING BOX FROM MASK
# ============================================================

y_min = int(np.min(weed_pixels[0]))
y_max = int(np.max(weed_pixels[0]))
x_min = int(np.min(weed_pixels[1]))
x_max = int(np.max(weed_pixels[1]))

image_with_box = image_rgb.copy()

cv2.rectangle(
    image_with_box,
    (x_min, y_min),
    (x_max, y_max),
    (255, 0, 0),
    thickness=4
)


# ============================================================
# COLORIZE MASK
# ============================================================

color_mask = np.zeros_like(image_rgb)

# Class 1: Carpetweed - Red
color_mask[mask == 1] = [255, 0, 0]

# Class 2: Morningglory - Green
color_mask[mask == 2] = [80, 180, 80]

# Class 3: Palmer Amaranth - Blue
color_mask[mask == 3] = [0, 90, 255]


# ============================================================
# CREATE OVERLAY
# ============================================================

overlay = image_rgb.copy()

weed_area = mask > 0

alpha = 0.45

overlay[weed_area] = (
    (1 - alpha) * image_rgb[weed_area]
    + alpha * color_mask[weed_area]
)

overlay = overlay.astype(np.uint8)


# ============================================================
# CREATE FINAL SCREENSHOT
# ============================================================

figure_save_path = OUTPUT_FOLDER / "sam_mask_generation.png"

plt.figure(figsize=(18, 5))

plt.subplot(1, 4, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(image_with_box)
plt.title("Bounding Box Annotation")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(color_mask)
plt.title("SAM-generated Pseudo Mask")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(overlay)
plt.title("Mask Overlay")
plt.axis("off")

plt.suptitle(
    "SAM-based Pseudo Mask Generation",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    figure_save_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSaved SAM screenshot:")
print(figure_save_path)


# ============================================================
# COPY TO CLEAN SCREENSHOTS FOLDER
# ============================================================

clean_copy_path = CLEAN_SCREENSHOTS_FOLDER / "sam_mask_generation.png"

shutil.copy2(
    figure_save_path,
    clean_copy_path
)

print("\nCopied to clean screenshots folder:")
print(clean_copy_path)

print("\nDone.")