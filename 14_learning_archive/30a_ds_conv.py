import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# PART 1: Atrous Spatial Pyramid Pooling (ASPP)
class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        # Branch 1: Normal 1x1 Convolution (Focuses on single pixels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
        # Branches 2, 3, 4: "Atrous" (Dilated) Convolutions (Zooms out to see the big picture)
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=6, dilation=6)
        self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=12, dilation=12)
        self.conv4 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=18, dilation=18)
        
        # Branch 5: Global Image Average (Looks at the entire image as a whole)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        # Final Mixer: Blends all 5 branches together
        self.final_conv = nn.Conv2d(out_channels * 5, out_channels, kernel_size=1)

    def forward(self, x):
        # Run the image features through all 5 branches simultaneously
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)
        
        # For branch 5, shrink the image, analyze it, and stretch it back to normal size
        x5 = self.global_pool(x)
        x5 = self.pool_conv(x5)
        x5 = F.interpolate(x5, size=x.shape[2:], mode='bilinear', align_corners=False)

        # Glue all 5 results together side-by-side
        fused = torch.cat([x1, x2, x3, x4, x5], dim=1)
        
        # Mix them into the final output
        return self.final_conv(fused)

# PART 2: The Pre-Trained Backbone (ResNet-34)
class DeepLabV3PlusEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Download a pre-trained ResNet-34 "brain" (Transfer Learning)
        resnet = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        
        # Slice off the final classification layers (we only want the feature extractor)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        
        # Connect the backbone to our ASPP scanner
        # ResNet-34 outputs 512 channels. We compress them to 256.
        self.aspp = ASPP(in_channels=512, out_channels=256)

    def forward(self, x):
        # Step 1: Extract basic shapes and textures using the pre-trained brain
        features = self.backbone(x)
        
        # Step 2: Understand the "context" using the ASPP scanner
        context = self.aspp(features)
        
        return context

# --- Test to make sure it works ---
if __name__ == "__main__":
    model = DeepLabV3PlusEncoder()
    dummy_image = torch.randn(1, 3, 256, 256)
    output = model(dummy_image)
    
    print("Input shape:", dummy_image.shape)
    print("Output context shape:", output.shape)