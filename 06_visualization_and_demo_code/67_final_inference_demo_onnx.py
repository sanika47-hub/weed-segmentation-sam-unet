import os
import numpy as np
import onnxruntime as ort
import matplotlib.pyplot as plt

from PIL import Image

# PATHS

ONNX_MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model_stable.onnx"

# You can give either:
# 1. One image path
# 2. One folder path
INPUT_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\images"

OUTPUT_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\final_onnx_inference_demo_outputs"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# SETTINGS

IMAGE_SIZE = 256

CLASS_NAMES = {
    0: "Background",
    1: "Carpetweed",
    2: "Morningglory",
    3: "Palmer Amaranth"
}

# LOAD ONNX MODEL

session = ort.InferenceSession(
    ONNX_MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print("ONNX model loaded successfully")
print("Input name:", input_name)
print("Output name:", output_name)

# COLLECT IMAGE PATHS

def collect_image_paths(input_path):

    valid_extensions = (
        ".jpg",
        ".jpeg",
        ".png"
    )

    image_paths = []

    if os.path.isfile(input_path):

        if input_path.lower().endswith(valid_extensions):
            image_paths.append(input_path)

    elif os.path.isdir(input_path):

        for file_name in os.listdir(input_path):

            if file_name.lower().endswith(valid_extensions):

                image_path = os.path.join(
                    input_path,
                    file_name
                )

                image_paths.append(image_path)

    image_paths = sorted(image_paths)

    return image_paths

# PREPROCESS IMAGE

def preprocess_image(image_path):

    original_image = Image.open(image_path).convert("RGB")

    resized_image = original_image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.BILINEAR
    )

    image_np = np.array(resized_image).astype(np.float32)

    image_np = image_np / 255.0

    # Convert from [H, W, C] to [C, H, W]
    image_np = np.transpose(
        image_np,
        (2, 0, 1)
    )

    # Add batch dimension: [1, C, H, W]
    image_np = np.expand_dims(
        image_np,
        axis=0
    )

    return original_image, resized_image, image_np

# COLORIZE MASK

def colorize_mask(mask):

    color_mask = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8
    )

    # Background = black
    color_mask[mask == 0] = [0, 0, 0]

    # Carpetweed = red
    color_mask[mask == 1] = [255, 0, 0]

    # Morningglory = green
    color_mask[mask == 2] = [0, 255, 0]

    # Palmer Amaranth = blue
    color_mask[mask == 3] = [0, 0, 255]

    return color_mask

# CREATE OVERLAY

def create_overlay(image_np, mask, alpha=0.45):

    color_mask = colorize_mask(mask)

    overlay = image_np.copy()

    weed_area = mask > 0

    overlay[weed_area] = (
        (1 - alpha) * image_np[weed_area]
        + alpha * color_mask[weed_area]
    )

    overlay = overlay.astype(np.uint8)

    return overlay

# RUN INFERENCE

def run_inference(image_path):

    original_image, resized_image, input_tensor = preprocess_image(
        image_path
    )

    output = session.run(
        [output_name],
        {
            input_name: input_tensor
        }
    )[0]

    predicted_mask = np.argmax(
        output,
        axis=1
    )

    predicted_mask = predicted_mask.squeeze(0)

    return resized_image, predicted_mask

# SAVE RESULT

def save_result(image_path, resized_image, predicted_mask):

    image_np = np.array(resized_image).astype(np.uint8)

    predicted_color_mask = colorize_mask(
        predicted_mask
    )

    overlay = create_overlay(
        image_np=image_np,
        mask=predicted_mask,
        alpha=0.45
    )

    image_name = os.path.splitext(
        os.path.basename(image_path)
    )[0]

    save_path = os.path.join(
        OUTPUT_FOLDER,
        image_name + "_onnx_prediction.png"
    )

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image_np)
    plt.title("Input Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(predicted_color_mask)
    plt.title("Predicted Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title("Prediction Overlay")
    plt.axis("off")

    plt.suptitle(
        "ONNX Weed Segmentation Inference",
        fontsize=14
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    return save_path

# MAIN

image_paths = collect_image_paths(
    INPUT_PATH
)

print("Images found:", len(image_paths))

if len(image_paths) == 0:

    print("No images found. Check INPUT_PATH.")

else:

    for index, image_path in enumerate(image_paths):

        resized_image, predicted_mask = run_inference(
            image_path
        )

        unique_classes = np.unique(
            predicted_mask
        )

        predicted_class_names = [
            CLASS_NAMES[int(class_id)]
            for class_id in unique_classes
        ]

        save_path = save_result(
            image_path=image_path,
            resized_image=resized_image,
            predicted_mask=predicted_mask
        )

        print("\nImage:", index + 1, "/", len(image_paths))
        print("Input:", image_path)
        print("Predicted class IDs:", unique_classes)
        print("Predicted classes:", predicted_class_names)
        print("Saved:", save_path)


print("\n==============================")
print("FINAL ONNX INFERENCE DEMO COMPLETE")
print("==============================")
print("Output folder:")
print(OUTPUT_FOLDER)

print("\nColor Legend:")
print("Black  = Background")
print("Red    = Carpetweed")
print("Green  = Morningglory")
print("Blue   = Palmer Amaranth")