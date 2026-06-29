import torch
import torch.nn as nn


class DoubleConv(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels
    ):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                3,
                padding=1
            ),

            nn.ReLU(inplace=True)

        )

    def forward(
        self,
        x
    ):

        return self.conv(x)


class Down(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels
    ):

        super().__init__()

        self.conv = DoubleConv(
            in_channels,
            out_channels
        )

        self.pool = nn.MaxPool2d(2)

    def forward(
        self,
        x
    ):

        x = self.conv(x)

        skip = x

        x = self.pool(x)

        return x, skip


x = torch.randn(
    1,
    3,
    256,
    256
)

down1 = Down(3,64)
down2 = Down(64,128)
down3 = Down(128,256)
down4 = Down(256,512)

x, skip1 = down1(x)
print("Down1:", x.shape)

x, skip2 = down2(x)
print("Down2:", x.shape)

x, skip3 = down3(x)
print("Down3:", x.shape)

x, skip4 = down4(x)
print("Down4:", x.shape)