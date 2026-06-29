# Semantic Segmentation for Weed Detection using SAM and U-Net

## Overview

This project performs semantic segmentation for weed detection in agricultural field images.
The model predicts weed regions at pixel level and classifies them into three weed species.

The original dataset had bounding-box annotations, so Segment Anything Model was used to generate pseudo segmentation masks.
These masks were then used to train a U-Net model.

This is not crop-vs-weed segmentation because the dataset does not contain a separate crop class.
The project focuses on weed species segmentation.

## Classes

| Class ID | Class Name |
|---|---|
| 0 | Background |
| 1 | Carpetweed |
| 2 | Morningglory |
| 3 | Palmer Amaranth |

Background includes soil, shadows, non-target greenery, and unannotated regions.

## Dataset

Dataset used: CottonWeedDet3

| Split | Images | Masks |
|---|---:|---:|
| Train | 676 | 676 |
| Validation | 84 | 84 |
| Test | 86 | 86 |

Total clean image-mask pairs: 846

## Methodology

Images -> Bounding-box Annotations -> SAM-generated Pseudo Masks -> U-Net Training -> Evaluation -> ONNX Export -> UI Demo

## Final Results

| Metric | Value |
|---|---:|
| Overall Pixel Accuracy | 83.89% |
| Mean Weed IoU | 27.79% |
| Mean Weed Dice Score | 42.50% |

## Class-wise Results

| Class | IoU | Dice |
|---|---:|---:|
| Background | 0.8440 | 0.9154 |
| Carpetweed | 0.2264 | 0.3692 |
| Morningglory | 0.1840 | 0.3108 |
| Palmer Amaranth | 0.4234 | 0.5949 |

## Model Files

- Final PyTorch model: best_unet_aug_earlystop_model.pth
- Final ONNX model: best_unet_aug_earlystop_model_stable.onnx
- PyTorch vs ONNX Pixel Agreement: 99.9977%

## UI Demo

A premium agriculture-themed Gradio UI was created for inference demonstration.

Run UI:

```bash
python 06_visualization_and_demo_code/70_premium_agro_ui.py
```

Open:

```text
http://127.0.0.1:7860
```

## Folder Structure

```text
Weed_Segmentation_CLEAN_FINAL/
├── 01_core_code/
├── 02_sam_mask_generation_code/
├── 03_dataset_preparation_code/
├── 04_training_code/
├── 05_evaluation_code/
├── 06_visualization_and_demo_code/
├── 07_onnx_and_benchmark_code/
├── 08_models/
├── 09_onnx_models/
├── 10_metrics_and_logs/
├── 11_visual_results/
├── 12_dataset/
├── 13_documentation/
├── screenshots/
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations

- Crop class is not separately annotated.
- Only three weed species are segmented.
- Masks are SAM-generated pseudo masks, not manually corrected masks.
- UI runs locally.

## Conclusion

This project builds a complete weed segmentation pipeline using SAM-generated pseudo masks and U-Net.
It includes dataset preparation, model training, evaluation, ONNX export, benchmarking, and a Gradio-based UI demo.