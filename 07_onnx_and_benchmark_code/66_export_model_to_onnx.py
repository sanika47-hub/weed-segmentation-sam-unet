import os
import torch

from a48_unet_model import UNet

# MODEL PATHS

PYTORCH_MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model.pth"

ONNX_MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model.onnx"

# SETTINGS

IMAGE_SIZE = 256
NUM_CLASSES = 4
OPSET_VERSION = 17

# DEVICE

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

if device == "cuda":
    print("GPU name:", torch.cuda.get_device_name(0))

# LOAD MODEL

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
print("Model path:", PYTORCH_MODEL_PATH)

# CREATE DUMMY INPUT
# Shape:
# batch size = 1
# channels = 3
# height = 256
# width = 256

dummy_input = torch.randn(
    1,
    3,
    IMAGE_SIZE,
    IMAGE_SIZE
).to(device)

print("Dummy input shape:", dummy_input.shape)

# EXPORT TO ONNX
print("\nExporting model to ONNX...")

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
    }
)

print("ONNX export complete")
print("ONNX model saved at:", ONNX_MODEL_PATH)

# CHECK ONNX FILE SIZE

if os.path.exists(ONNX_MODEL_PATH):

    file_size_bytes = os.path.getsize(ONNX_MODEL_PATH)

    file_size_mb = file_size_bytes / (1024 * 1024)

    print("\nONNX file size:", round(file_size_mb, 2), "MB")

else:
    print("ONNX file was not created")

# VERIFY ONNX MODEL

print("\nVerifying ONNX model...")

try:
    import onnx

    onnx_model = onnx.load(ONNX_MODEL_PATH)

    onnx.checker.check_model(onnx_model)

    print("ONNX model structure is valid")

except Exception as error:

    print("ONNX verification failed")
    print("Error:", error)

# OPTIONAL ONNXRUNTIME TEST

print("\nTesting ONNX Runtime inference...")

try:
    import onnxruntime as ort
    import numpy as np

    session = ort.InferenceSession(
        ONNX_MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    dummy_numpy = dummy_input.cpu().numpy().astype(np.float32)

    output = session.run(
        [output_name],
        {
            input_name: dummy_numpy
        }
    )

    print("ONNX Runtime inference successful")
    print("ONNX output shape:", output[0].shape)

except Exception as error:

    print("ONNX Runtime test skipped or failed")
    print("Error:", error)

# FINAL SUMMARY

print("\n==============================")
print("ONNX EXPORT SUMMARY")
print("==============================")

print("Original PyTorch model:")
print(PYTORCH_MODEL_PATH)

print("\nExported ONNX model:")
print(ONNX_MODEL_PATH)

print("\nInput shape:")
print("[batch_size, 3, 256, 256]")

print("\nOutput shape:")
print("[batch_size, 4, 256, 256]")

print("\nONNX export process complete")