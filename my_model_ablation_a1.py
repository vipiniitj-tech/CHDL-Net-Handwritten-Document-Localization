
import torch
import torch.nn as nn

from my_model import (
    Encoder,
    ConvBlock,
    Decoder,
    LocalizationHead
)


class CHDLNetA1(nn.Module):

    def __init__(self):
        super().__init__()

        # 1. Encoder: unchanged
        self.enc1 = Encoder(1, 32)
        self.enc2 = Encoder(32, 64)
        self.enc3 = Encoder(64, 128)
        self.enc4 = Encoder(128, 256)

        # 2. Standard convolutional bottleneck
        # Replaces the original MultiScaleBottleneck
        self.bottleneck = ConvBlock(256, 512)

        # 3. Decoder: unchanged
        self.dec4 = Decoder(512, 256, 256)
        self.dec3 = Decoder(256, 128, 128)
        self.dec2 = Decoder(128, 64, 64)
        self.dec1 = Decoder(64, 32, 32)

        # 4. Localization head: unchanged
        self.head = LocalizationHead(32)

    def forward(self, x):

        # Encoder
        f1, x = self.enc1(x)
        f2, x = self.enc2(x)
        f3, x = self.enc3(x)
        f4, x = self.enc4(x)

        # Standard bottleneck
        x = self.bottleneck(x)

        # Decoder with skip connections
        x = self.dec4(x, f4)
        x = self.dec3(x, f3)
        x = self.dec2(x, f2)
        x = self.dec1(x, f1)

        # Localization logits
        logits = self.head(x)

        return logits


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = CHDLNetA1().to(device)
    model.eval()

    # Smaller test image to verify architecture
    dummy_input = torch.randn(
        1, 1, 256, 256
    ).to(device)

    with torch.no_grad():
        output = model(dummy_input)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("========== CHDL-Net A1 ==========")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)
    print("Device:", device)
    print("A1 architecture test successful!")
