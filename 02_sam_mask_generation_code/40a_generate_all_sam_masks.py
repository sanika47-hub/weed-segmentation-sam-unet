import os
import json
import cv2
import torch
import numpy as np
from tqdm import tqdm

from segment_anything import sam_model_registry
from segment_anything import SamPredictor

# PATHS

IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\images"

ANNOTATION_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\annotations"

MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\sam models\checkpoints\sam_vit_b_01ec64.pth"

OUTPUT_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\generated_masks_all"

# CLASS MAP

CLASS_MAP = {
    "carpetweed": 1,
    "morningglory": 2,
    "palmer_amaranth": 3
}

# CREATE OUTPUT FOLDER

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# LOAD SAM

device = "cuda" if torch.cuda.is_available() else "cpu"

sam = sam_model_registry["vit_b"](
    checkpoint=MODEL_PATH
)

sam.to(device)

predictor = SamPredictor(sam)

print("SAM Loaded On:", device)

# GET ALL JSON FILES

json_files = [
    f for f in os.listdir(ANNOTATION_FOLDER)
    if f.endswith(".json")
]

json_files = sorted(json_files)

print("Total JSON Files Found:", len(json_files))

# COUNTERS

processed_count = 0
skipped_count = 0

# PROCESS ALL JSON FILES

for json_file in tqdm(json_files, desc="Generating SAM Masks"):

    json_path = os.path.join(
        ANNOTATION_FOLDER,
        json_file
    )

    with open(json_path, "r") as f:
        data = json.load(f)

    for image_info in data.values():

        filename = image_info["filename"]

        image_path = os.path.join(
            IMAGE_FOLDER,
            filename
        )

        image = cv2.imread(image_path)

        if image is None:
            print("Image not found, skipping:", filename)
            skipped_count += 1
            continue

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        height = image.shape[0]
        width = image.shape[1]

        final_mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        predictor.set_image(image)

        regions = image_info["regions"]

        if len(regions) == 0:
            print("No regions found, skipping:", filename)
            skipped_count += 1
            continue

        for region in regions:

            box = region["shape_attributes"]

            x = int(box["x"])
            y = int(box["y"])
            w = int(box["width"])
            h = int(box["height"])

            # Clamp box values inside image boundary
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width, x + w)
            y2 = min(height, y + h)

            weed_class = region["region_attributes"]["class"]

            if weed_class not in CLASS_MAP:
                print("Unknown class, skipping:", weed_class)
                continue

            class_id = CLASS_MAP[weed_class]

            input_box = np.array(
                [x1, y1, x2, y2]
            )

            with torch.no_grad():
                masks, scores, logits = predictor.predict(
                    box=input_box,
                    multimask_output=True
                )

            best_mask = masks[np.argmax(scores)]

            final_mask[best_mask == True] = class_id

        mask_name = os.path.splitext(filename)[0] + ".png"

        save_path = os.path.join(
            OUTPUT_FOLDER,
            mask_name
        )

        cv2.imwrite(save_path, final_mask)

        processed_count += 1

# FINAL SUMMARY

print("\nMask Generation Complete")
print("Processed Images:", processed_count)
print("Skipped Images:", skipped_count)
print("Masks Saved In:", OUTPUT_FOLDER)