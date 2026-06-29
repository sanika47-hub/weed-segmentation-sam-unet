import os
import torch
import onnx
import onnxruntime as ort
import numpy as np

from a48_unet_model import UNet

# MODEL PATHS

PYTORCH_MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model.pth"

ONNX_MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model_stable.onnx"

# SETTINGS

IMAGE_SIZE = 256
NUM_CLASSES = 4
OPSET_VERSION = 17

# DEVICE

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

if device == "cuda":
    print("GPU name:", torch.cuda.get_device_name(0))

# LOAD PYTORCH MODEL

model = UNet(
    in_channels=3,
    out_channels=NUM_CLASSES
)

model.load_state_dict(
    torch.load(PYTORCH_MODEL_PATH, map_location=device)
)

model = model.to(device)
model.eval()

print("PyTorch model loaded successfully")

# DUMMY INPUT

dummy_input = torch.randn(
    1,
    3,
    IMAGE_SIZE,
    IMAGE_SIZE,
    dtype=torch.float32
).to(device)

print("Dummy input shape:", dummy_input.shape)

# PYTORCH OUTPUT FOR COMPARISON

with torch.no_grad():

    pytorch_output = model(dummy_input)

pytorch_output_np = pytorch_output.cpu().numpy()

print("PyTorch output shape:", pytorch_output_np.shape)

# EXPORT TO ONNX USING STABLE LEGACY EXPORTER

print("\nExporting stable ONNX model...")

torch.onnx.export(
    model,
    dummy_input,
    ONNX_MODEL_PATH,
    export_params=True,
    opset_version=OPSET_VERSION,
    do_constant_folding=True,
    input_names=["input_image"],
    output_names=["segmentation_output"],
    dynamic_axes={
        "input_image": {
            0: "batch_size"
        },
        "segmentation_output": {
            0: "batch_size"
        }
    },
    dynamo=False
)

print("Stable ONNX export complete")
print("ONNX model saved at:", ONNX_MODEL_PATH)

# FILE SIZE CHECK

if os.path.exists(ONNX_MODEL_PATH):

    file_size_mb = os.path.getsize(ONNX_MODEL_PATH) / (1024 * 1024)

    print("ONNX file size:", round(file_size_mb, 2), "MB")

else:

    print("ONNX file not found")

# ONNX STRUCTURE CHECK

print("\nChecking ONNX model...")

onnx_model = onnx.load(ONNX_MODEL_PATH)

onnx.checker.check_model(onnx_model)

print("ONNX model structure is valid")

# ONNX RUNTIME OUTPUT CHECK

print("\nTesting ONNX Runtime output...")

session = ort.InferenceSession(
    ONNX_MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

onnx_output = session.run(
    [output_name],
    {
        input_name: dummy_input.cpu().numpy().astype(np.float32)
    }
)[0]

print("ONNX output shape:", onnx_output.shape)

# COMPARE PYTORCH AND ONNX OUTPUTS

absolute_difference = np.abs(
    pytorch_output_np - onnx_output
)

max_difference = absolute_difference.max()
mean_difference = absolute_difference.mean()

print("\nPyTorch vs ONNX comparison:")
print("Max difference:", max_difference)
print("Mean difference:", mean_difference)

if max_difference < 1e-3:

    print("ONNX output matches PyTorch output closely")

else:

    print("ONNX output difference is higher than expected")

# FINAL SUMMARY

print("\n==============================")
print("STABLE ONNX EXPORT SUMMARY")
print("==============================")

print("PyTorch model:")
print(PYTORCH_MODEL_PATH)

print("\nStable ONNX model:")
print(ONNX_MODEL_PATH)

print("\nInput shape:")
print("[batch_size, 3, 256, 256]")

print("\nOutput shape:")
print("[batch_size, 4, 256, 256]")

print("\nStable ONNX export complete")