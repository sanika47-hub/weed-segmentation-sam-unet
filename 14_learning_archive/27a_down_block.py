import torch
import torch.nn as nn

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels, kernel_size=3, padding=1
            ),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)
    
#down block
class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.down = nn.Sequential(
            DoubleConv(
                in_channels, out_channels),

            nn.MaxPool2d(
                kernel_size=2
            )

        )

    def forward(
            self, x
    ):
        return self.down(x)
    
# Testing
x = torch.randn(1, 3, 256, 256)

model = Down(3, 64)

output = model(x)

print("Input Shape:", x.shape)
print("Output Shape:", output.shape)
    
