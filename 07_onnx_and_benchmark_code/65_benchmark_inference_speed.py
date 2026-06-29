import time
import torch

from torch.utils.data import DataLoader

from final_dataset_class_safe import WeedSegmentationDataset
from a48_unet_model import UNet

# TEST DATASET PATHS
TEST_IMAGE_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\images"

TEST_MASK_FOLDER = r"C:\Users\Admin\Desktop\Weed detection sk\CottonWeedDet3\final_dataset\test\masks"

# FINAL BEST MODEL PATH
MODEL_PATH = r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model.pth"

# SETTINGS

IMAGE_SIZE = 256
NUM_CLASSES = 4

BATCH_SIZES_TO_TEST = [1, 2, 4, 8]

WARMUP_BATCHES = 5

# DEVICE

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

if device == "cuda":
    print("GPU name:", torch.cuda.get_device_name(0))

# LOAD TEST DATASET

test_dataset = WeedSegmentationDataset(
    image_folder=TEST_IMAGE_FOLDER,
    mask_folder=TEST_MASK_FOLDER,
    image_size=IMAGE_SIZE
)

print("Test samples:", len(test_dataset))

# LOAD FINAL MODEL

model = UNet(
    in_channels=3,
    out_channels=NUM_CLASSES
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model = model.to(device)

model.eval()

print("Final model loaded successfully")

# COUNT MODEL PARAMETERS

total_params = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_params = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nModel parameters:")
print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)

# BENCHMARK FUNCTION

def benchmark_batch_size(batch_size):

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    print("\n====================================")
    print("Benchmarking batch size:", batch_size)
    print("Total batches:", len(test_loader))
    print("====================================")

    # WARMUP

    print("Warming up GPU/model...")

    with torch.no_grad():

        for batch_index, (images, masks) in enumerate(test_loader):

            images = images.to(device)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            if device == "cuda":
                torch.cuda.synchronize()

            if batch_index + 1 >= WARMUP_BATCHES:
                break

    print("Warmup complete")

    # TIMED INFERENCE

    total_images = 0

    pure_inference_time = 0.0

    end_to_end_start = time.perf_counter()

    with torch.no_grad():

        for images, masks in test_loader:

            batch_count = images.shape[0]

            images = images.to(device)

            if device == "cuda":
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            if device == "cuda":
                torch.cuda.synchronize()

            end_time = time.perf_counter()

            pure_inference_time += end_time - start_time

            total_images += batch_count

    if device == "cuda":
        torch.cuda.synchronize()

    end_to_end_end = time.perf_counter()

    end_to_end_time = end_to_end_end - end_to_end_start

    # CALCULATE SPEED

    pure_time_per_image = pure_inference_time / total_images

    pure_fps = total_images / pure_inference_time

    end_to_end_time_per_image = end_to_end_time / total_images

    end_to_end_fps = total_images / end_to_end_time

    print("\nResults for batch size:", batch_size)

    print("Total images processed:", total_images)

    print("\nPure model inference:")
    print("Total inference time:", pure_inference_time, "seconds")
    print("Average time per image:", pure_time_per_image, "seconds")
    print("Average time per image:", pure_time_per_image * 1000, "ms")
    print("FPS:", pure_fps)

    print("\nEnd-to-end pipeline:")
    print("Total time:", end_to_end_time, "seconds")
    print("Average time per image:", end_to_end_time_per_image, "seconds")
    print("Average time per image:", end_to_end_time_per_image * 1000, "ms")
    print("FPS:", end_to_end_fps)

    return {
        "batch_size": batch_size,
        "total_images": total_images,
        "pure_inference_time": pure_inference_time,
        "pure_time_per_image": pure_time_per_image,
        "pure_fps": pure_fps,
        "end_to_end_time": end_to_end_time,
        "end_to_end_time_per_image": end_to_end_time_per_image,
        "end_to_end_fps": end_to_end_fps
    }

# RUN BENCHMARKS

all_results = []

for batch_size in BATCH_SIZES_TO_TEST:

    result = benchmark_batch_size(
        batch_size=batch_size
    )

    all_results.append(result)

# FIND BEST FPS

best_result = max(
    all_results,
    key=lambda result: result["pure_fps"]
)

print("\n====================================")
print("FINAL BENCHMARK SUMMARY")
print("====================================")

for result in all_results:

    print("\nBatch size:", result["batch_size"])
    print("Pure model FPS:", result["pure_fps"])
    print("Pure model ms/image:", result["pure_time_per_image"] * 1000)
    print("End-to-end FPS:", result["end_to_end_fps"])
    print("End-to-end ms/image:", result["end_to_end_time_per_image"] * 1000)

print("\nBest pure model FPS achieved at batch size:", best_result["batch_size"])
print("Best pure model FPS:", best_result["pure_fps"])
print("Best pure model ms/image:", best_result["pure_time_per_image"] * 1000)

# SAVE RESULTS TO TEXT FILE

OUTPUT_FILE = r"C:\Users\Admin\Desktop\Weed detection sk\inference_benchmark_results.txt"

with open(OUTPUT_FILE, "w") as file:

    file.write("Inference Benchmark Results\n")
    file.write("===========================\n\n")

    file.write("Device: " + str(device) + "\n")

    if device == "cuda":
        file.write("GPU: " + torch.cuda.get_device_name(0) + "\n")

    file.write("Image size: " + str(IMAGE_SIZE) + " x " + str(IMAGE_SIZE) + "\n")
    file.write("Test samples: " + str(len(test_dataset)) + "\n")
    file.write("Total parameters: " + str(total_params) + "\n")
    file.write("Trainable parameters: " + str(trainable_params) + "\n\n")

    for result in all_results:

        file.write("Batch size: " + str(result["batch_size"]) + "\n")

        file.write("Pure model FPS: " + str(result["pure_fps"]) + "\n")
        file.write("Pure model ms/image: " + str(result["pure_time_per_image"] * 1000) + "\n")

        file.write("End-to-end FPS: " + str(result["end_to_end_fps"]) + "\n")
        file.write("End-to-end ms/image: " + str(result["end_to_end_time_per_image"] * 1000) + "\n")

        file.write("\n")

    file.write("Best pure model FPS batch size: " + str(best_result["batch_size"]) + "\n")
    file.write("Best pure model FPS: " + str(best_result["pure_fps"]) + "\n")
    file.write("Best pure model ms/image: " + str(best_result["pure_time_per_image"] * 1000) + "\n")

print("\nBenchmark results saved at:")
print(OUTPUT_FILE)

print("\nInference speed benchmark complete")