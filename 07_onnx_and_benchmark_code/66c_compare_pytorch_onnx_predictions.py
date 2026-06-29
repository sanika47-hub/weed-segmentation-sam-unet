import torch
import numpy as np
import onnxruntime as ort

from torch.utils.data import DataLoader

from final_dataset_class_safe import WeedSegmentationDataset
from a48_unet_model import UNet

# PATHS

TEST_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\images"
TEST_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\masks"

PYTORCH_MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model.pth"
ONNX_MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model_stable.onnx"

# SETTINGS

IMAGE_SIZE = 256
NUM_CLASSES = 4
BATCH_SIZE = 1

# DEVICE

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# LOAD TEST DATASET

test_dataset = WeedSegmentationDataset(
    image_folder=TEST_IMAGE_FOLDER,
    mask_folder=TEST_MASK_FOLDER,
    image_size=IMAGE_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test samples:", len(test_dataset))

# LOAD PYTORCH MODEL

pytorch_model = UNet(
    in_channels=3,
    out_channels=NUM_CLASSES
)

pytorch_model.load_state_dict(
    torch.load(PYTORCH_MODEL_PATH, map_location=device)
)

pytorch_model = pytorch_model.to(device)
pytorch_model.eval()

print("PyTorch model loaded")

# LOAD ONNX MODEL

onnx_session = ort.InferenceSession(
    ONNX_MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

onnx_input_name = onnx_session.get_inputs()[0].name
onnx_output_name = onnx_session.get_outputs()[0].name

print("ONNX model loaded")

# COMPARE PREDICTION MASKS

total_pixels = 0
same_pixels = 0

total_images = 0
perfect_match_images = 0

all_image_agreements = []

with torch.no_grad():

    for batch_index, (images, masks) in enumerate(test_loader):

        # PYTORCH PREDICTION

        images_gpu = images.to(device)

        pytorch_output = pytorch_model(images_gpu)

        pytorch_prediction = torch.argmax(
            pytorch_output,
            dim=1
        )

        pytorch_prediction_np = pytorch_prediction.cpu().numpy()

        # ONNX PREDICTION

        images_np = images.numpy().astype(np.float32)

        onnx_output = onnx_session.run(
            [onnx_output_name],
            {
                onnx_input_name: images_np
            }
        )[0]

        onnx_prediction_np = np.argmax(
            onnx_output,
            axis=1
        )

        # COMPARE MASKS

        match_mask = pytorch_prediction_np == onnx_prediction_np

        image_same_pixels = match_mask.sum()
        image_total_pixels = match_mask.size

        image_agreement = image_same_pixels / image_total_pixels

        all_image_agreements.append(image_agreement)

        same_pixels += image_same_pixels
        total_pixels += image_total_pixels

        total_images += 1

        if image_agreement == 1.0:
            perfect_match_images += 1

        print(
            "Image",
            batch_index,
            "| Agreement:",
            round(image_agreement * 100, 4),
            "%"
        )

# FINAL SUMMARY

overall_agreement = same_pixels / total_pixels

average_image_agreement = sum(all_image_agreements) / len(all_image_agreements)

minimum_image_agreement = min(all_image_agreements)
maximum_image_agreement = max(all_image_agreements)

print("\n==============================")
print("PYTORCH VS ONNX MASK COMPARISON")
print("==============================")

print("Total images:", total_images)
print("Perfect match images:", perfect_match_images)

print("\nOverall pixel agreement:", overall_agreement)
print("Overall pixel agreement (%):", overall_agreement * 100)

print("\nAverage image agreement (%):", average_image_agreement * 100)
print("Minimum image agreement (%):", minimum_image_agreement * 100)
print("Maximum image agreement (%):", maximum_image_agreement * 100)

if overall_agreement > 0.99:
    print("\nResult: ONNX predictions match PyTorch very closely")
elif overall_agreement > 0.95:
    print("\nResult: ONNX predictions are acceptable")
else:
    print("\nResult: ONNX predictions differ noticeably; use PyTorch model for final demo")

print("\nComparison complete")