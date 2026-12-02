import torch
import torch.nn as nn
import torch.nn.functional as F
class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(in_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels,
                      kernel_size=3, padding=1, bias=False),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


class Encoder(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        # Feature extraction
        self.conv = ConvBlock(in_channels, out_channels)

        # Spatial downsampling
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

    def forward(self, x):

        # Extract features
        features = self.conv(x)

        # Reduce spatial dimensions
        down = self.pool(features)

        # Return both outputs
        return features, down

class Encoder(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        # Feature extraction
        self.conv = ConvBlock(in_channels, out_channels)

        # Spatial downsampling
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

    def forward(self, x):

        # Extract features
        features = self.conv(x)

        # Reduce spatial dimensions
        down = self.pool(features)

        # Return both outputs
        return features, down
if __name__ == "__main__":

    encoder = Encoder(1, 32)

    x = torch.randn(1, 1, 512, 512)

    features, down = encoder(x)

    print("Input:", x.shape)
    print("Skip features:", features.shape)
    print("Downsampled:", down.shape)

class MultiScaleBottleneck(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        # Divide output channels among four branches
        branch_channels = out_channels // 4

        # Branch 1: Local features
        self.branch1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                branch_channels,
                kernel_size=3,
                padding=1,
                dilation=1,
                bias=False
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        # Branch 2: Medium-scale features
        self.branch2 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                branch_channels,
                kernel_size=3,
                padding=2,
                dilation=2,
                bias=False
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        # Branch 3: Larger-scale features
        self.branch3 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                branch_channels,
                kernel_size=3,
                padding=4,
                dilation=4,
                bias=False
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        # Branch 4: Channel projection
        self.branch4 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                branch_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True)
        )

        # Fuse all extracted features
        self.fusion = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        # Parallel feature extraction
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x4 = self.branch4(x)

        # Combine features along channel dimension
        combined = torch.cat(
            [x1, x2, x3, x4],
            dim=1
        )

        # Feature fusion
        output = self.fusion(combined)

        return output
if __name__ == "__main__":

    model = MultiScaleBottleneck(256, 512)

    x = torch.randn(1, 256, 32, 32)

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

class Decoder(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels):

        super().__init__()

        # Convolution after concatenation
        self.conv = ConvBlock(
            in_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):

        # Step 1: Upsample deep features
        x = F.interpolate(
            x,
            size=skip.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        # Step 2: Combine encoder and decoder features
        x = torch.cat(
            [x, skip],
            dim=1
        )

        # Step 3: Refine combined features
        x = self.conv(x)

        return x
if __name__ == "__main__":

    decoder = Decoder(
        in_channels=512,
        skip_channels=256,
        out_channels=256
    )

    # Bottleneck features
    x = torch.randn(1, 512, 32, 32)

    # Encoder skip features
    skip = torch.randn(1, 256, 64, 64)

    output = decoder(x, skip)

    print("Decoder input:", x.shape)
    print("Skip input:", skip.shape)
    print("Decoder output:", output.shape)

class LocalizationHead(nn.Module):

    def __init__(self, in_channels):

        super().__init__()

        self.output = nn.Conv2d(
            in_channels,
            1,
            kernel_size=1
        )

    def forward(self, x):

        logits = self.output(x)

        return logits

class CHDLNet(nn.Module):

    def __init__(self):

        super().__init__()

        # --------------------------------
        # 1. ENCODER
        # --------------------------------

        self.enc1 = Encoder(1, 32)
        self.enc2 = Encoder(32, 64)
        self.enc3 = Encoder(64, 128)
        self.enc4 = Encoder(128, 256)

        # --------------------------------
        # 2. MULTI-SCALE BOTTLENECK
        # --------------------------------

        self.bottleneck = MultiScaleBottleneck(
            256, 512
        )

        # --------------------------------
        # 3. DECODER
        # --------------------------------

        self.dec4 = Decoder(512, 256, 256)
        self.dec3 = Decoder(256, 128, 128)
        self.dec2 = Decoder(128, 64, 64)
        self.dec1 = Decoder(64, 32, 32)

        # --------------------------------
        # 4. LOCALIZATION HEAD
        # --------------------------------

        self.head = LocalizationHead(32)

    def forward(self, x):

        # ENCODER
        f1, x = self.enc1(x)
        f2, x = self.enc2(x)
        f3, x = self.enc3(x)
        f4, x = self.enc4(x)

        # BOTTLENECK
        x = self.bottleneck(x)

        # DECODER
        x = self.dec4(x, f4)
        x = self.dec3(x, f3)
        x = self.dec2(x, f2)
        x = self.dec1(x, f1)

        # LOCALIZATION
        logits = self.head(x)

        return logits

if __name__ == "__main__":

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Initialize our model
    model = CHDLNet().to(device)

    # Set evaluation mode
    model.eval()

    # Create a dummy grayscale document
    dummy_input = torch.randn(
        1, 1, 512, 512
    ).to(device)

    # Forward pass
    with torch.no_grad():

        output = model(dummy_input)

        probability_map = torch.sigmoid(output)

    # Count parameters
    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    # Display results
    print("========== CHDL-Net ==========")

    print("Input shape:", dummy_input.shape)

    print("Output shape:", output.shape)

    print("Probability map:", probability_map.shape)

    print("Total parameters:", total_params)

    print("Trainable parameters:", trainable_params)

    print("Device:", device)

    print("Model test successful!")
