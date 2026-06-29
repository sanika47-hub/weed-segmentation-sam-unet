import torch
import torch.nn as nn

# SIMPLE U-NET

class SimpleUNet(nn.Module):

    def __init__(self):

        super(SimpleUNet, self).__init__()

        # ENCODER

        self.encoder = nn.Sequential(

            nn.Conv2d(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(
                kernel_size=2
            )
        )

        # DECODER

        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(
                in_channels=16,
                out_channels=3,
                kernel_size=2,
                stride=2
            )
        )

    # FORWARD PASS

    def forward(self, x):

        x = self.encoder(x)

        x = self.decoder(x)

        return x

# CREATE MODEL

model = SimpleUNet()

# DUMMY INPUT

x = torch.randn(
    1,
    3,
    256,
    256
)

# MODEL OUTPUT

output = model(x)

# PRINT SHAPES

print(
    "Input Shape :",
    x.shape
)

print(
    "Output Shape :",
    output.shape
)