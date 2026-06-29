\# Semantic Segmentation for Weed Detection using SAM and U-Net



This project performs pixel-level weed species segmentation from agricultural field images.



The original CottonWeedDet3 dataset contained bounding-box annotations. SAM was used to generate pseudo segmentation masks, and a U-Net model was trained using these masks.



\## Classes



0 - Background  

1 - Carpetweed  

2 - Morningglory  

3 - Palmer Amaranth  



\## Final Dataset



Train: 676 images  

Validation: 84 images  

Test: 86 images  

Total: 846 image-mask pairs  



\## Final Results



Overall Pixel Accuracy: 83.89%  

Mean Weed IoU: 27.79%  

Mean Weed Dice Score: 42.50%  



\## Final Model



PyTorch model: best\_unet\_aug\_earlystop\_model.pth  

ONNX model: best\_unet\_aug\_earlystop\_model\_stable.onnx  



\## UI Demo



A Gradio-based UI was created for local inference. The UI shows the input image, predicted mask, overlay result, and weed coverage summary.



\## Main Technologies



Python  

PyTorch  

OpenCV  

SAM  

U-Net  

ONNX  

Gradio  



\## Conclusion



This project builds a complete weed segmentation pipeline including dataset preparation, SAM mask generation, U-Net training, evaluation, ONNX export, benchmarking, UI demo, report, and presentation.

