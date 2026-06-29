import os
import time
import numpy as np
import onnxruntime as ort
import gradio as gr

from PIL import Image

# MODEL PATHS

MODEL_PATH_OPTIONS = [
    r"C:\Users\Admin\Desktop\Weed detection sk\Weed_Segmentation_CLEAN_FINAL\09_onnx_models\best_unet_aug_earlystop_model_stable.onnx",
    r"C:\Users\Admin\Desktop\Weed detection sk\best_unet_aug_earlystop_model_stable.onnx",
]

ONNX_MODEL_PATH = None

for path in MODEL_PATH_OPTIONS:
    if os.path.exists(path):
        ONNX_MODEL_PATH = path
        break

if ONNX_MODEL_PATH is None:
    raise FileNotFoundError(
        "ONNX model not found. Please check best_unet_aug_earlystop_model_stable.onnx path."
    )

# SETTINGS

IMAGE_SIZE = 256

CLASS_NAMES = {
    0: "Background",
    1: "Carpetweed",
    2: "Morningglory",
    3: "Palmer Amaranth",
}

# LOAD ONNX MODEL

available_providers = ort.get_available_providers()

if "CUDAExecutionProvider" in available_providers:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
else:
    providers = ["CPUExecutionProvider"]

session = ort.InferenceSession(
    ONNX_MODEL_PATH,
    providers=providers,
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print("ONNX model loaded successfully")
print("Model path:", ONNX_MODEL_PATH)
print("Providers:", providers)
print("Input name:", input_name)
print("Output name:", output_name)

# IMAGE PREPROCESSING

def preprocess_image(input_image):
    """
    Convert uploaded PIL image into ONNX model input format.

    Args:
        input_image: Uploaded PIL image from Gradio.

    Returns:
        resized_image: PIL image resized to IMAGE_SIZE.
        input_tensor: NumPy tensor with shape [1, 3, 256, 256].
    """

    image = input_image.convert("RGB")

    resized_image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.BILINEAR,
    )

    image_np = np.array(resized_image).astype(np.float32)
    image_np = image_np / 255.0

    image_np = np.transpose(
        image_np,
        (2, 0, 1),
    )

    input_tensor = np.expand_dims(
        image_np,
        axis=0,
    )

    return resized_image, input_tensor

# MASK COLORIZATION

def colorize_mask(mask):
    """
    Convert predicted class mask into RGB color mask.

    Class colors:
    0 = Background = Dark charcoal
    1 = Carpetweed = Red
    2 = Morningglory = Elegant green
    3 = Palmer Amaranth = Blue
    """

    color_mask = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8,
    )

    color_mask[mask == 0] = [10, 18, 14]
    color_mask[mask == 1] = [220, 73, 57]
    color_mask[mask == 2] = [76, 140, 83]
    color_mask[mask == 3] = [67, 112, 190]

    return color_mask

# OVERLAY CREATION

def create_overlay(image_np, mask, alpha=0.52):
    """
    Blend predicted segmentation mask with original image.

    Args:
        image_np: Original RGB image as NumPy array.
        mask: Predicted class mask.
        alpha: Blending strength.

    Returns:
        Overlay image as NumPy array.
    """

    color_mask = colorize_mask(mask)

    overlay = image_np.copy()

    weed_area = mask > 0

    overlay[weed_area] = (
        (1 - alpha) * image_np[weed_area]
        + alpha * color_mask[weed_area]
    )

    overlay = overlay.astype(np.uint8)

    return overlay

# COVERAGE CALCULATION

def calculate_coverage(mask):
    """
    Calculate pixel coverage for each weed class.

    Args:
        mask: Predicted class mask.

    Returns:
        Dictionary containing pixel count and percentage per class.
    """

    total_pixels = mask.size

    coverage = {}

    for class_id in [1, 2, 3]:

        pixel_count = int(np.sum(mask == class_id))
        percentage = (pixel_count / total_pixels) * 100

        coverage[class_id] = {
            "name": CLASS_NAMES[class_id],
            "pixels": pixel_count,
            "percentage": percentage,
        }

    return coverage

# HTML DASHBOARD

def create_dashboard_html(coverage, inference_time_ms):
    """
    Create animated result dashboard as HTML.
    """

    carpetweed_percentage = coverage[1]["percentage"]
    morningglory_percentage = coverage[2]["percentage"]
    palmer_percentage = coverage[3]["percentage"]

    carpetweed_pixels = coverage[1]["pixels"]
    morningglory_pixels = coverage[2]["pixels"]
    palmer_pixels = coverage[3]["pixels"]

    total_weed_percentage = (
        carpetweed_percentage
        + morningglory_percentage
        + palmer_percentage
    )

    html = f"""
    <div class="dashboard result-enter">

        <div class="main-metric">
            <div class="metric-label">Total Predicted Weed Region</div>
            <div class="metric-value">{total_weed_percentage:.2f}%</div>
            <div class="metric-note">
                Combined pixel coverage of all detected weed species
            </div>
        </div>

        <div class="metric-row">

            <div class="mini-card red">
                <div class="mini-title">Carpetweed</div>
                <div class="mini-value">{carpetweed_percentage:.2f}%</div>
                <div class="mini-note">{carpetweed_pixels} pixels</div>
            </div>

            <div class="mini-card green">
                <div class="mini-title">Morningglory</div>
                <div class="mini-value">{morningglory_percentage:.2f}%</div>
                <div class="mini-note">{morningglory_pixels} pixels</div>
            </div>

            <div class="mini-card blue">
                <div class="mini-title">Palmer Amaranth</div>
                <div class="mini-value">{palmer_percentage:.2f}%</div>
                <div class="mini-note">{palmer_pixels} pixels</div>
            </div>

        </div>

        <div class="system-strip">
            <span>U-Net ONNX Model</span>
            <span>Input: 256 × 256</span>
            <span>Inference: {inference_time_ms:.2f} ms</span>
            <span>Semantic Segmentation</span>
        </div>

    </div>
    """

    return html

# TEXT REPORT

def create_report_text(coverage):
    """
    Create text-based segmentation report.
    """

    detected_classes = []

    for class_id in [1, 2, 3]:

        if coverage[class_id]["percentage"] > 0.15:
            detected_classes.append(CLASS_NAMES[class_id])

    if len(detected_classes) == 0:
        detected_text = "No dominant weed species detected."
    else:
        detected_text = ", ".join(detected_classes)

    total_weed = (
        coverage[1]["percentage"]
        + coverage[2]["percentage"]
        + coverage[3]["percentage"]
    )

    report = ""
    report += "FIELD SEGMENTATION SUMMARY\n"
    report += "==========================\n\n"

    report += "Detected Weed Species:\n"
    report += detected_text + "\n\n"

    report += "Total Predicted Weed Region:\n"
    report += f"{total_weed:.2f}%\n\n"

    report += "Class-wise Coverage:\n"
    report += f"- Carpetweed: {coverage[1]['percentage']:.2f}% "
    report += f"({coverage[1]['pixels']} pixels)\n"

    report += f"- Morningglory: {coverage[2]['percentage']:.2f}% "
    report += f"({coverage[2]['pixels']} pixels)\n"

    report += f"- Palmer Amaranth: {coverage[3]['percentage']:.2f}% "
    report += f"({coverage[3]['pixels']} pixels)\n\n"

    report += "Color Legend:\n"
    report += "Red   = Carpetweed\n"
    report += "Green = Morningglory\n"
    report += "Blue  = Palmer Amaranth\n"
    report += "Dark  = Background\n\n"

    report += "Scientific Note:\n"
    report += "This model performs weed species segmentation.\n"
    report += "It is not crop-vs-weed segmentation because crop class is not annotated.\n"
    report += "Background includes soil, shadows, non-target greenery, and unannotated regions.\n"

    return report

# MAIN PREDICTION FUNCTION

def predict_weed_segmentation(input_image, progress=gr.Progress()):
    """
    Run ONNX inference and return original image, mask, overlay, dashboard, and report.
    """

    if input_image is None:

        blank = Image.new(
            "RGB",
            (IMAGE_SIZE, IMAGE_SIZE),
            color=(246, 241, 231),
        )

        empty_html = """
        <div class="empty-state">
            <div class="loader-ring"></div>
            <div class="empty-title">Waiting for Field Image</div>
            <div class="empty-text">
                Upload an agricultural field image to start weed segmentation.
            </div>
        </div>
        """

        empty_report = (
            "System ready.\n\n"
            "Upload an agricultural field image and click Run Weed Segmentation."
        )

        return blank, blank, blank, empty_html, empty_report

    progress(0.10, desc="Preparing field image...")
    resized_image, input_tensor = preprocess_image(input_image)

    progress(0.35, desc="Running ONNX model inference...")
    start_time = time.perf_counter()

    output = session.run(
        [output_name],
        {
            input_name: input_tensor.astype(np.float32),
        },
    )[0]

    end_time = time.perf_counter()
    inference_time_ms = (end_time - start_time) * 1000

    progress(0.65, desc="Generating segmentation mask...")
    predicted_mask = np.argmax(
        output,
        axis=1,
    )

    predicted_mask = predicted_mask.squeeze(0)

    image_np = np.array(resized_image).astype(np.uint8)

    color_mask = colorize_mask(predicted_mask)

    progress(0.82, desc="Creating overlay visualization...")
    overlay = create_overlay(
        image_np=image_np,
        mask=predicted_mask,
        alpha=0.52,
    )

    progress(0.95, desc="Preparing dashboard...")
    coverage = calculate_coverage(predicted_mask)

    dashboard_html = create_dashboard_html(
        coverage=coverage,
        inference_time_ms=inference_time_ms,
    )

    report_text = create_report_text(coverage)

    progress(1.00, desc="Scan complete.")

    return (
        resized_image,
        Image.fromarray(color_mask),
        Image.fromarray(overlay),
        dashboard_html,
        report_text,
    )

# CUSTOM CSS

custom_css = """

/* ============================================================
   PAGE BACKGROUND
   ============================================================ */

body {
    background:
        radial-gradient(circle at top left, rgba(198, 163, 89, 0.15), transparent 28%),
        radial-gradient(circle at bottom right, rgba(76, 111, 81, 0.13), transparent 34%),
        linear-gradient(135deg, #f6f1e7 0%, #edf0e8 46%, #fbf8f0 100%) !important;
}

.gradio-container {
    max-width: 1440px !important;
    margin: auto !important;
    font-family: Inter, Segoe UI, sans-serif !important;
    background:
        radial-gradient(circle at top left, rgba(255, 255, 255, 0.78), transparent 30%),
        radial-gradient(circle at bottom right, rgba(196, 155, 76, 0.12), transparent 36%),
        transparent !important;
    animation: pageFadeIn 0.8s ease-out;
}


/* ============================================================
   PAGE LOADING OVERLAY
   ============================================================ */

#intro-loader {
    position: fixed;
    inset: 0;
    z-index: 9999;
    background:
        radial-gradient(circle at top, rgba(218, 177, 96, 0.18), transparent 32%),
        linear-gradient(135deg, #202a22 0%, #2f3a2e 45%, #f6f1e7 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    animation: introLoaderHide 2.4s ease forwards;
    pointer-events: none;
}

.loader-box {
    width: 320px;
    padding: 30px;
    border-radius: 28px;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.22);
    backdrop-filter: blur(18px);
    text-align: center;
    box-shadow: 0 25px 60px rgba(0, 0, 0, 0.25);
    animation: loaderFloat 1.8s ease-in-out infinite alternate;
}

.loader-leaf {
    width: 62px;
    height: 62px;
    border-radius: 60% 5% 60% 5%;
    background: linear-gradient(135deg, #d6b56d, #6f8f59);
    margin: 0 auto 18px auto;
    transform: rotate(-45deg);
    box-shadow: 0 0 26px rgba(214, 181, 109, 0.55);
    animation: leafPulse 1.3s ease-in-out infinite alternate;
}

.loader-title {
    color: #fffdf6;
    font-size: 25px;
    font-weight: 950;
    letter-spacing: 0.5px;
    margin-bottom: 6px;
}

.loader-subtitle {
    color: #f2e4bd;
    font-size: 13px;
    letter-spacing: 1.5px;
    font-weight: 750;
}


/* ============================================================
   HERO SECTION
   ============================================================ */

#hero {
    position: relative;
    overflow: hidden;
    margin: 12px 0 22px 0;
    border-radius: 32px;
    padding: 32px;
    background:
        linear-gradient(135deg, rgba(27, 38, 30, 0.97), rgba(58, 68, 53, 0.94)),
        radial-gradient(circle at top right, rgba(218, 177, 96, 0.30), transparent 34%);
    box-shadow:
        0 26px 65px rgba(40, 52, 38, 0.24),
        inset 0 1px 0 rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.24);
    animation: heroEnter 1.0s ease-out;
}

#hero::before {
    content: "";
    position: absolute;
    width: 380px;
    height: 380px;
    right: -120px;
    top: -140px;
    background: radial-gradient(circle, rgba(218, 177, 96, 0.28), transparent 64%);
    animation: slowFloat 7s ease-in-out infinite alternate;
}

#hero::after {
    content: "";
    position: absolute;
    left: -45%;
    top: 0;
    height: 100%;
    width: 35%;
    background: linear-gradient(
        90deg,
        transparent,
        rgba(255, 255, 255, 0.16),
        transparent
    );
    transform: skewX(-20deg);
    animation: heroShine 5.5s ease-in-out infinite;
}

#kicker {
    position: relative;
    z-index: 2;
    color: #f2dca3;
    font-size: 13px;
    font-weight: 850;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

#title {
    position: relative;
    z-index: 2;
    color: #fffdf6;
    font-size: 46px;
    line-height: 1.05;
    font-weight: 950;
    letter-spacing: -1px;
    margin-bottom: 10px;
    animation: titleFade 1.1s ease-out;
}

#subtitle {
    position: relative;
    z-index: 2;
    color: #e9eee3;
    font-size: 17px;
    max-width: 880px;
    line-height: 1.55;
    animation: slideUp 1s ease-out;
}

#hero-badges {
    position: relative;
    z-index: 2;
    margin-top: 19px;
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}

.badge {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.23);
    color: #fffdf6;
    padding: 8px 13px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 750;
    backdrop-filter: blur(12px);
    transition: all 0.25s ease;
}

.badge:hover {
    transform: translateY(-2px);
    background: rgba(218, 177, 96, 0.20);
    box-shadow: 0 8px 18px rgba(0, 0, 0, 0.18);
}


/* ============================================================
   CARDS
   ============================================================ */

.card {
    background: rgba(255, 255, 255, 0.84) !important;
    border-radius: 26px !important;
    border: 1px solid rgba(92, 107, 82, 0.14) !important;
    padding: 18px !important;
    box-shadow:
        0 20px 50px rgba(65, 72, 55, 0.12),
        inset 0 1px 0 rgba(255, 255, 255, 0.55) !important;
    backdrop-filter: blur(16px);
    animation: cardEnter 0.9s ease-out;
}

.upload-card {
    background:
        linear-gradient(180deg, rgba(255, 255, 255, 0.94), rgba(252, 249, 240, 0.82)) !important;
}


/* ============================================================
   BUTTON
   ============================================================ */

button {
    position: relative !important;
    overflow: hidden !important;
    background: linear-gradient(135deg, #2d4733, #7c8f62, #d6b56d) !important;
    color: white !important;
    font-weight: 900 !important;
    border: none !important;
    border-radius: 16px !important;
    padding: 14px !important;
    box-shadow:
        0 14px 30px rgba(45, 71, 51, 0.28),
        0 0 0 rgba(214, 181, 109, 0.0) !important;
    animation: softPulse 2.8s ease-in-out infinite;
}

button::after {
    content: "";
    position: absolute;
    top: 0;
    left: -80%;
    width: 50%;
    height: 100%;
    background: linear-gradient(
        90deg,
        transparent,
        rgba(255, 255, 255, 0.38),
        transparent
    );
    transform: skewX(-20deg);
    animation: buttonSweep 3.8s ease-in-out infinite;
}

button:hover {
    transform: translateY(-2px) scale(1.01);
    box-shadow:
        0 20px 42px rgba(45, 71, 51, 0.36),
        0 0 22px rgba(214, 181, 109, 0.28) !important;
}


/* ============================================================
   FORM ELEMENTS
   ============================================================ */

label {
    color: #243226 !important;
    font-weight: 850 !important;
    letter-spacing: 0.2px !important;
}

.image-container {
    border-radius: 20px !important;
    overflow: hidden !important;
    border: 1px solid rgba(92, 107, 82, 0.13) !important;
    box-shadow: 0 14px 34px rgba(65, 72, 55, 0.12) !important;
    background: white !important;
    transition: all 0.3s ease;
}

.image-container:hover {
    transform: translateY(-3px);
    box-shadow:
        0 20px 42px rgba(65, 72, 55, 0.16),
        0 0 0 1px rgba(214, 181, 109, 0.20) !important;
}

textarea {
    background: #fffdf7 !important;
    border: 1px solid rgba(92, 107, 82, 0.16) !important;
    border-radius: 18px !important;
    color: #1d2b20 !important;
    font-family: Consolas, monospace !important;
    font-size: 14px !important;
    box-shadow: inset 0 1px 8px rgba(65, 72, 55, 0.05) !important;
}


/* ============================================================
   DASHBOARD
   ============================================================ */

.dashboard {
    margin-bottom: 16px;
}

.result-enter {
    animation: resultEnter 0.9s ease-out;
}

.main-metric {
    background:
        linear-gradient(135deg, #fffdf7, #f7f4ea);
    border: 1px solid rgba(92, 107, 82, 0.14);
    border-radius: 26px;
    padding: 22px;
    margin-bottom: 14px;
    box-shadow:
        0 16px 40px rgba(65, 72, 55, 0.10),
        inset 0 1px 0 rgba(255, 255, 255, 0.65);
    animation: gentleFloat 4s ease-in-out infinite alternate;
}

.metric-label {
    color: #5b6255;
    font-size: 14px;
    font-weight: 850;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}

.metric-value {
    color: #263c2d;
    font-size: 48px;
    font-weight: 950;
    line-height: 1.05;
    margin-top: 5px;
}

.metric-note {
    color: #77786f;
    margin-top: 5px;
    font-size: 14px;
}

.metric-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
}

.mini-card {
    background: rgba(255, 255, 255, 0.94);
    border-radius: 22px;
    padding: 16px;
    box-shadow: 0 14px 32px rgba(65, 72, 55, 0.09);
    border: 1px solid rgba(92, 107, 82, 0.12);
    transition: all 0.28s ease;
    animation: cardEnter 0.9s ease-out;
}

.mini-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 20px 42px rgba(65, 72, 55, 0.14);
}

.mini-title {
    color: #5f665c;
    font-size: 13px;
    font-weight: 850;
    letter-spacing: 0.8px;
}

.mini-value {
    font-size: 31px;
    font-weight: 950;
    margin-top: 4px;
}

.mini-note {
    color: #7c8278;
    font-size: 12px;
    margin-top: 3px;
}

.red .mini-value {
    color: #d9483b;
}

.green .mini-value {
    color: #4c8c53;
}

.blue .mini-value {
    color: #3b6fbf;
}

.red {
    border-top: 5px solid #d9483b;
}

.green {
    border-top: 5px solid #6f8f59;
}

.blue {
    border-top: 5px solid #3b6fbf;
}

.system-strip {
    margin-top: 14px;
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
}

.system-strip span {
    background: #263126;
    color: #f6f1e7;
    border-radius: 999px;
    padding: 8px 12px;
    font-size: 13px;
    font-weight: 750;
    box-shadow: 0 8px 18px rgba(65, 72, 55, 0.16);
}


/* ============================================================
   EMPTY STATE
   ============================================================ */

.empty-state {
    background: rgba(255, 255, 255, 0.86);
    border: 1px dashed rgba(92, 107, 82, 0.30);
    border-radius: 26px;
    padding: 32px;
    text-align: center;
    box-shadow: 0 12px 28px rgba(65, 72, 55, 0.08);
    animation: breathe 2.5s ease-in-out infinite alternate;
}

.empty-title {
    color: #263c2d;
    font-size: 24px;
    font-weight: 950;
}

.empty-text {
    color: #767b70;
    margin-top: 6px;
    font-size: 14px;
}

.loader-ring {
    width: 45px;
    height: 45px;
    border: 4px solid rgba(92, 107, 82, 0.16);
    border-top: 4px solid #d6b56d;
    border-radius: 50%;
    margin: 0 auto 16px auto;
    animation: ringSpin 1.1s linear infinite;
}

#footer {
    text-align: center;
    margin-top: 18px;
    color: #5f685b;
    font-size: 13px;
    font-weight: 750;
}


/* ============================================================
   ANIMATIONS
   ============================================================ */

@keyframes introLoaderHide {
    0% {
        opacity: 1;
        visibility: visible;
    }
    75% {
        opacity: 1;
        visibility: visible;
    }
    100% {
        opacity: 0;
        visibility: hidden;
    }
}

@keyframes loaderFloat {
    from {
        transform: translateY(0px);
    }
    to {
        transform: translateY(-9px);
    }
}

@keyframes leafPulse {
    from {
        transform: rotate(-45deg) scale(1);
        opacity: 0.78;
    }
    to {
        transform: rotate(-45deg) scale(1.08);
        opacity: 1;
    }
}

@keyframes pageFadeIn {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes heroEnter {
    from {
        opacity: 0;
        transform: translateY(18px) scale(0.985);
    }
    to {
        opacity: 1;
        transform: translateY(0) scale(1);
    }
}

@keyframes heroShine {
    0% {
        left: -45%;
        opacity: 0;
    }
    35% {
        opacity: 0.8;
    }
    70% {
        left: 115%;
        opacity: 0;
    }
    100% {
        left: 115%;
        opacity: 0;
    }
}

@keyframes slowFloat {
    from {
        transform: translateY(0px) scale(1);
    }
    to {
        transform: translateY(24px) scale(1.08);
    }
}

@keyframes titleFade {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes slideUp {
    from {
        opacity: 0;
        transform: translateY(18px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes cardEnter {
    from {
        opacity: 0;
        transform: translateY(16px) scale(0.985);
    }
    to {
        opacity: 1;
        transform: translateY(0) scale(1);
    }
}

@keyframes resultEnter {
    from {
        opacity: 0;
        transform: translateY(18px) scale(0.98);
        filter: blur(5px);
    }
    to {
        opacity: 1;
        transform: translateY(0) scale(1);
        filter: blur(0px);
    }
}

@keyframes gentleFloat {
    from {
        transform: translateY(0);
    }
    to {
        transform: translateY(-4px);
    }
}

@keyframes softPulse {
    0% {
        box-shadow:
            0 14px 30px rgba(45, 71, 51, 0.28),
            0 0 0 0 rgba(214, 181, 109, 0.22);
    }
    70% {
        box-shadow:
            0 14px 30px rgba(45, 71, 51, 0.28),
            0 0 0 12px rgba(214, 181, 109, 0.00);
    }
    100% {
        box-shadow:
            0 14px 30px rgba(45, 71, 51, 0.28),
            0 0 0 0 rgba(214, 181, 109, 0.00);
    }
}

@keyframes buttonSweep {
    0% {
        left: -85%;
    }
    45% {
        left: 125%;
    }
    100% {
        left: 125%;
    }
}

@keyframes breathe {
    from {
        transform: scale(1);
        box-shadow: 0 12px 28px rgba(65, 72, 55, 0.08);
    }
    to {
        transform: scale(1.006);
        box-shadow: 0 18px 38px rgba(65, 72, 55, 0.12);
    }
}

@keyframes ringSpin {
    from {
        transform: rotate(0deg);
    }
    to {
        transform: rotate(360deg);
    }
}


/* ============================================================
   RESPONSIVE
   ============================================================ */

@media screen and (max-width: 900px) {
    #title {
        font-size: 34px;
    }

    .metric-row {
        grid-template-columns: 1fr;
    }

    .metric-value {
        font-size: 38px;
    }
}

"""

# GRADIO APP

with gr.Blocks(
    css=custom_css,
    title="AgroVision Field Intelligence",
) as demo:

    gr.HTML(
        """
        <div id="intro-loader">
            <div class="loader-box">
                <div class="loader-leaf"></div>
                <div class="loader-title">AgroVision</div>
                <div class="loader-subtitle">INITIALIZING FIELD INTELLIGENCE</div>
            </div>
        </div>
        """
    )

    gr.HTML(
        """
        <div id="hero">
            <div id="kicker">Precision Agriculture • Deep Learning • Semantic Segmentation</div>
            <div id="title">AgroVision Field Intelligence</div>
            <div id="subtitle">
                A modern AI interface for pixel-level weed species segmentation in agricultural field images.
                Upload a field image to generate the predicted weed mask, overlay visualization, and coverage analysis.
            </div>
            <div id="hero-badges">
                <span class="badge">SAM-generated Masks</span>
                <span class="badge">U-Net Model</span>
                <span class="badge">ONNX Inference</span>
                <span class="badge">Pixel-level Weed Mapping</span>
            </div>
        </div>
        """
    )

    with gr.Row():

        with gr.Column(scale=1):

            with gr.Group(elem_classes=["card", "upload-card"]):

                input_image = gr.Image(
                    type="pil",
                    label="Upload Field Image",
                )

                scan_button = gr.Button(
                    "Run Weed Segmentation",
                )

                report_output = gr.Textbox(
                    label="Segmentation Report",
                    lines=16,
                )

        with gr.Column(scale=2):

            dashboard_output = gr.HTML(
                """
                <div class="empty-state">
                    <div class="loader-ring"></div>
                    <div class="empty-title">Ready for Analysis</div>
                    <div class="empty-text">
                        Upload an image and run segmentation to view coverage results.
                    </div>
                </div>
                """
            )

            with gr.Row():

                original_output = gr.Image(
                    type="pil",
                    label="Input Image",
                )

                mask_output = gr.Image(
                    type="pil",
                    label="Predicted Mask",
                )

                overlay_output = gr.Image(
                    type="pil",
                    label="Overlay Result",
                )

    gr.HTML(
        """
        <div id="footer">
            Color Legend: Red = Carpetweed | Green = Morningglory | Blue = Palmer Amaranth | Dark = Background
        </div>
        """
    )

    scan_button.click(
        fn=predict_weed_segmentation,
        inputs=input_image,
        outputs=[
            original_output,
            mask_output,
            overlay_output,
            dashboard_output,
            report_output,
        ],
    )

# LAUNCH APP

if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )