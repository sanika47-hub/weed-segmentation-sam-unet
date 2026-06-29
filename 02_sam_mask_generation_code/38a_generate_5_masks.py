import os
import json
import cv2
import torch
import numpy as np

from segment_anything import sam_model_registry
from segment_anything import SamPredictor

# PATHS

IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\images"

ANNOTATION_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\annotations"

MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\sam models\checkpoints\sam_vit_b_01ec64.pth"

OUTPUT_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\generated_masks_5"

# CLASS MAP

CLASS_MAP = {
    "carpetweed": 1,
    "morningglory": 2,
    "palmer_amaranth": 3
}

# CREATE OUTPUT FOLDER IF NOT EXISTS

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# LOAD SAM

device = "cuda" if torch.cuda.is_available() else "cpu"

sam = sam_model_registry["vit_b"](
    checkpoint=MODEL_PATH
)

sam.to(device)

predictor = SamPredictor(sam)

print("SAM Loaded On:", device)

# GET FIRST 5 JSON FILES

json_files = [
    f for f in os.listdir(ANNOTATION_FOLDER)
    if f.endswith(".json")
]

json_files = json_files[:5]

print("\nTotal JSON files selected:", len(json_files))

# PROCESS EACH JSON FILE

for json_file in json_files:

    json_path = os.path.join(ANNOTATION_FOLDER, json_file)

    with open(json_path, "r") as f:
        data = json.load(f)

    for image_info in data.values():

        filename = image_info["filename"]

        image_path = os.path.join(IMAGE_FOLDER, filename)

        image = cv2.imread(image_path)

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # CREATE EMPTY FINAL MASK

        height = image.shape[0]
        width = image.shape[1]

        final_mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        # GIVE IMAGE TO SAM

        predictor.set_image(image)

        # PROCESS ALL REGIONS IN IMAGE

        for region in image_info["regions"]:

            box = region["shape_attributes"]

            x = int(box["x"])
            y = int(box["y"])
            w = int(box["width"])
            h = int(box["height"])

            weed_class = region["region_attributes"]["class"]

            class_id = CLASS_MAP[weed_class]

            input_box = np.array(
                [x, y, x + w, y + h]
            )

            masks, scores, logits = predictor.predict(
                box=input_box,
                multimask_output=True
            )

            best_mask = masks[np.argmax(scores)]

            final_mask[best_mask == True] = class_id

        # SAVE MASK

        mask_name = os.path.splitext(filename)[0] + ".png"

        save_path = os.path.join(
            OUTPUT_FOLDER,
            mask_name
        )

        cv2.imwrite(save_path, final_mask)

        print("\nSaved Mask:", mask_name)
        print("Unique Values:", np.unique(final_mask))