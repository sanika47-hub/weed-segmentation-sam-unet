import torch
import torch.nn as nn

# DOUBLE CONVOLUTION BLOCK

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        )


    def forward(self, x):

        return self.conv(x)

# FULL U-NET MODEL

class UNet(nn.Module):

    def __init__(self, in_channels=3, out_channels=4):

        super().__init__()

        # ENCODER

        self.enc1 = DoubleConv(in_channels, 64)

        self.enc2 = DoubleConv(64, 128)

        self.enc3 = DoubleConv(128, 256)

        self.enc4 = DoubleConv(256, 512)

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        # BOTTLENECK

        self.bottleneck = DoubleConv(512, 1024)

        # DECODER

        self.up4 = nn.ConvTranspose2d(
            1024,
            512,
            kernel_size=2,
            stride=2
        )

        self.dec4 = DoubleConv(1024, 512)

        self.up3 = nn.ConvTranspose2d(
            512,
            256,
            kernel_size=2,
            stride=2
        )

        self.dec3 = DoubleConv(512, 256)

        self.up2 = nn.ConvTranspose2d(
            256,
            128,
            kernel_size=2,
            stride=2
        )

        self.dec2 = DoubleConv(256, 128)

        self.up1 = nn.ConvTranspose2d(
            128,
            64,
            kernel_size=2,
            stride=2
        )

        self.dec1 = DoubleConv(128, 64)

        # FINAL OUTPUT LAYER

        self.final_conv = nn.Conv2d(
            64,
            out_channels,
            kernel_size=1
        )


    def forward(self, x):

        # ENCODER FORWARD PASS

        skip1 = self.enc1(x)

        x = self.pool(skip1)

        skip2 = self.enc2(x)

        x = self.pool(skip2)

        skip3 = self.enc3(x)

        x = self.pool(skip3)

        skip4 = self.enc4(x)

        x = self.pool(skip4)

        # BOTTLENECK

        x = self.bottleneck(x)

        # DECODER FORWARD PASS

        x = self.up4(x)

        x = torch.cat(
            [x, skip4],
            dim=1
        )

        x = self.dec4(x)

        x = self.up3(x)

        x = torch.cat(
            [x, skip3],
            dim=1
        )

        x = self.dec3(x)

        x = self.up2(x)

        x = torch.cat(
            [x, skip2],
            dim=1
        )

        x = self.dec2(x)

        x = self.up1(x)

        x = torch.cat(
            [x, skip1],
            dim=1
        )

        x = self.dec1(x)

        # FINAL CLASS PREDICTION

        output = self.final_conv(x)

        return output

# TEST MODEL

if __name__ == "__main__":

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = UNet(
        in_channels=3,
        out_channels=4
    ).to(device)

    x = torch.randn(
        1,
        3,
        256,
        256
    ).to(device)

    y = model(x)

    print("Device:", device)

    print("Input shape:", x.shape)

    print("Output shape:", y.shape)

    print("Model created successfully")