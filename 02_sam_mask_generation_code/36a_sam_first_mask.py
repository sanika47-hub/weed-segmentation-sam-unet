# import os
# import json
# import cv2
# import torch
# import numpy as np
# import matplotlib.pyplot as plt

# from segment_anything import sam_model_registry, SamPredictor

# # PATHS

# IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\images"
# ANNOTATION_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\annotations"
# MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\sam models\checkpoints\sam_vit_b_01ec64.pth"

# # LOAD SAM

# device = "cuda" if torch.cuda.is_available() else "cpu"

# sam = sam_model_registry["vit_b"](
#     checkpoint=MODEL_PATH
# )

# sam.to(device)

# predictor = SamPredictor(sam)

# print("SAM Loaded On:", device)

# # READ ONE JSON FILE

# json_file = os.listdir(ANNOTATION_FOLDER)[0]
# json_path = os.path.join(ANNOTATION_FOLDER, json_file)

# with open(json_path, "r") as f:
#     data = json.load(f)

# # GET IMAGE AND FIRST BOX

# for image_info in data.values():

#     filename = image_info["filename"]

#     image_path = os.path.join(
#         IMAGE_FOLDER,
#         filename
#     )

#     image = cv2.imread(image_path)

#     image = cv2.cvtColor(
#         image,
#         cv2.COLOR_BGR2RGB
#     )

#     region = image_info["regions"][0]

#     box = region["shape_attributes"]

#     x = int(box["x"])
#     y = int(box["y"])
#     w = int(box["width"])
#     h = int(box["height"])

#     weed_class = region["region_attributes"]["class"]

#     input_box = np.array(
#         [x, y, x + w, y + h]
#     )

#     break

# # RUN SAM

# predictor.set_image(image)

# masks, scores, logits = predictor.predict(
#     box=input_box,
#     multimask_output=True
# )

# best_mask = masks[np.argmax(scores)]

# # VISUALIZE RESULT

# plt.figure(figsize=(12, 6))

# plt.subplot(1, 3, 1)
# plt.imshow(image)
# plt.title("Original Image")
# plt.axis("off")

# plt.subplot(1, 3, 2)
# plt.imshow(image)
# plt.gca().add_patch(
#     plt.Rectangle(
#         (x, y),
#         w,
#         h,
#         edgecolor="green",
#         facecolor="none",
#         linewidth=2
#     )
# )
# plt.title(f"Box: {weed_class}")
# plt.axis("off")

# plt.subplot(1, 3, 3)
# plt.imshow(image)
# plt.imshow(best_mask, alpha=0.5)
# plt.title("SAM Mask")
# plt.axis("off")

# plt.show()

import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from segment_anything import sam_model_registry, SamPredictor


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = r"C:\Users\Admin\Desktop\Weed detection sk"

SAM_CHECKPOINT = os.path.join(
    PROJECT_ROOT,
    "sam_models",
    "sam_vit_b_01ec64.pth"
)

OUTPUT_FOLDER = os.path.join(
    PROJECT_ROOT,
    "sam_first_mask_output"
)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# IMAGE SEARCH FOLDERS
# ============================================================
# This code automatically finds an existing image.
# So no wrong image path error will happen.

IMAGE_SEARCH_FOLDERS = [
    os.path.join(PROJECT_ROOT, "CottonWeedDet3", "images"),
    os.path.join(PROJECT_ROOT, "CottonWeedDet3", "final_dataset", "test", "images"),
    os.path.join(PROJECT_ROOT, "CottonWeedDet3", "final_dataset", "train", "images"),
]


# ============================================================
# FIND FIRST AVAILABLE IMAGE
# ============================================================

def find_first_image():
    """
    Find the first valid image from available dataset folders.
    """

    valid_extensions = (
        ".jpg",
        ".jpeg",
        ".png"
    )

    for folder in IMAGE_SEARCH_FOLDERS:

        if not os.path.exists(folder):
            print("Folder not found, skipping:", folder)
            continue

        image_files = []

        for file_name in os.listdir(folder):

            if file_name.lower().endswith(valid_extensions):

                image_files.append(file_name)

        image_files = sorted(image_files)

        if len(image_files) > 0:

            image_path = os.path.join(
                folder,
                image_files[0]
            )

            return image_path

    return None


# ============================================================
# LOAD IMAGE
# ============================================================

IMAGE_PATH = find_first_image()

if IMAGE_PATH is None:

    raise FileNotFoundError(
        "No image found. Check CottonWeedDet3 image folders."
    )

print("Selected image:")
print(IMAGE_PATH)

image_bgr = cv2.imread(IMAGE_PATH)

if image_bgr is None:

    raise FileNotFoundError(
        "Image could not be read. Check image path:\n" + IMAGE_PATH
    )

image_rgb = cv2.cvtColor(
    image_bgr,
    cv2.COLOR_BGR2RGB
)

height, width, channels = image_rgb.shape

print("Image shape:", image_rgb.shape)


# ============================================================
# LOAD SAM MODEL
# ============================================================

if not os.path.exists(SAM_CHECKPOINT):

    raise FileNotFoundError(
        "SAM checkpoint not found:\n" + SAM_CHECKPOINT
    )

device = "cuda" if torch.cuda.is_available() else "cpu"

sam = sam_model_registry["vit_b"](
    checkpoint=SAM_CHECKPOINT
)

sam.to(device=device)

predictor = SamPredictor(sam)

print("SAM Loaded On:", device)


# ============================================================
# CREATE SAMPLE BOX
# ============================================================
# Box format:
# [x1, y1, x2, y2]
#
# This creates a center box automatically.
# It is only for first SAM demo / screenshot.

x1 = int(width * 0.25)
y1 = int(height * 0.25)
x2 = int(width * 0.75)
y2 = int(height * 0.75)

input_box = np.array(
    [x1, y1, x2, y2]
)

print("Input box:", input_box)


# ============================================================
# RUN SAM PREDICTION
# ============================================================

predictor.set_image(image_rgb)

masks, scores, logits = predictor.predict(
    point_coords=None,
    point_labels=None,
    box=input_box,
    multimask_output=True
)

print("Masks generated:", masks.shape)
print("Scores:", scores)


# ============================================================
# SELECT BEST MASK
# ============================================================

best_mask_index = np.argmax(scores)

best_mask = masks[best_mask_index]

best_score = scores[best_mask_index]

print("Best mask index:", best_mask_index)
print("Best score:", best_score)


# ============================================================
# CREATE OVERLAY
# ============================================================

overlay = image_rgb.copy()

green_mask = np.zeros_like(image_rgb)

green_mask[:, :, 1] = 255

alpha = 0.45

overlay[best_mask] = (
    (1 - alpha) * image_rgb[best_mask]
    + alpha * green_mask[best_mask]
)

overlay = overlay.astype(np.uint8)


# ============================================================
# DRAW BOX ON IMAGE
# ============================================================

image_with_box = image_rgb.copy()

cv2.rectangle(
    image_with_box,
    (x1, y1),
    (x2, y2),
    (255, 0, 0),
    thickness=4
)


# ============================================================
# SAVE MASK IMAGE
# ============================================================

mask_save_path = os.path.join(
    OUTPUT_FOLDER,
    "sam_generated_mask.png"
)

mask_uint8 = best_mask.astype(np.uint8) * 255

cv2.imwrite(
    mask_save_path,
    mask_uint8
)

print("Mask saved at:")
print(mask_save_path)


# ============================================================
# SAVE FINAL SCREENSHOT FIGURE
# ============================================================

figure_save_path = os.path.join(
    OUTPUT_FOLDER,
    "sam_mask_generation.png"
)

plt.figure(figsize=(18, 5))

plt.subplot(1, 4, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(image_with_box)
plt.title("Input Bounding Box")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(best_mask, cmap="gray")
plt.title("SAM Generated Mask")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(overlay)
plt.title("Mask Overlay")
plt.axis("off")

plt.suptitle(
    "SAM-based Pseudo Mask Generation",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    figure_save_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Final SAM screenshot saved at:")
print(figure_save_path)


# ============================================================
# ALSO COPY TO CLEAN SCREENSHOTS FOLDER
# ============================================================

clean_screenshots_folder = os.path.join(
    PROJECT_ROOT,
    "Weed_Segmentation_CLEAN_FINAL",
    "screenshots"
)

os.makedirs(
    clean_screenshots_folder,
    exist_ok=True
)

clean_copy_path = os.path.join(
    clean_screenshots_folder,
    "sam_mask_generation.png"
)

cv2.imwrite(
    clean_copy_path,
    cv2.cvtColor(
        cv2.imread(figure_save_path),
        cv2.COLOR_BGR2RGB
    )
)

print("Copied screenshot to:")
print(clean_copy_path)

print("\nSAM first mask demo complete.")