import os
import json
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from segment_anything import sam_model_registry
from segment_anything import SamPredictor

# PATHS

IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\images"

ANNOTATION_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\annotations"

MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\sam models\checkpoints\sam_vit_b_01ec64.pth"

# CLASS MAP

CLASS_MAP = {
    "carpetweed": 1,
    "morningglory": 2,
    "palmer_amaranth": 3
}

# LOAD SAM

device = "cuda" if torch.cuda.is_available() else "cpu"

sam = sam_model_registry["vit_b"](
    checkpoint=MODEL_PATH
)

sam.to(device)

predictor = SamPredictor(sam)

print("SAM Loaded On:", device)

# LOAD FIRST JSON FILE

json_file = os.listdir(ANNOTATION_FOLDER)[0]

json_path = os.path.join(
    ANNOTATION_FOLDER,
    json_file
)

with open(json_path, "r") as f:
    data = json.load(f)

# EXTRACT IMAGE INFO

for image_info in data.values():

    filename = image_info["filename"]

    image_path = os.path.join(
        IMAGE_FOLDER,
        filename
    )

    image = cv2.imread(image_path)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    break

# CREATE EMPTY MASK

height = image.shape[0]
width = image.shape[1]

final_mask = np.zeros(
    (height, width),
    dtype=np.uint8
)

# GIVE IMAGE TO SAM

predictor.set_image(image)

# PROCESS ALL WEEDS IN IMAGE

for region in image_info["regions"]:

    box = region["shape_attributes"]

    x = int(box["x"])
    y = int(box["y"])
    w = int(box["width"])
    h = int(box["height"])

    weed_class = region["region_attributes"]["class"]

    class_id = CLASS_MAP[weed_class]

    input_box = np.array(
        [
            x,
            y,
            x + w,
            y + h
        ]
    )

    masks, scores, logits = predictor.predict(
        box=input_box,
        multimask_output=True
    )

    best_mask = masks[np.argmax(scores)]

    final_mask[
        best_mask == True
    ] = class_id

# SAVE MASK

cv2.imwrite(
    "single_mask.png",
    final_mask
)

print("\nMask Saved Successfully")

print(
    "Unique Values In Mask:",
    np.unique(final_mask)
)

# VISUALIZATION

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.imshow(image)

plt.title("Original Image")

plt.axis("off")

plt.subplot(1, 2, 2)

plt.imshow(
    final_mask,
    cmap="nipy_spectral"
)

plt.title("Generated Multiclass Mask")

plt.colorbar()

plt.axis("off")

plt.show()