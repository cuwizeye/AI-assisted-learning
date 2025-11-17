import torch
import torch.nn as nn
import torch.nn.functional as F

class SegNet3D(nn.Module):
    def __init__(self, input_channels, num_classes):
        super(SegNet3D, self).__init__()
        # Encoder layers
        self.enc1 = nn.Sequential(
            nn.Conv3d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool3d(2, stride=2, return_indices=True)

        self.enc2 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True)
        )
        self.pool2 = nn.MaxPool3d(2, stride=2, return_indices=True)

        self.enc3 = nn.Sequential(
            nn.Conv3d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True)
        )
        self.pool3 = nn.MaxPool3d(2, stride=2, return_indices=True)

        # Decoder layers corresponding to encoder layers
        self.dec3 = nn.Sequential(
            nn.Conv3d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.Conv3d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True)
        )
        self.unpool3 = nn.MaxUnpool3d(2, stride=2)

        self.dec2 = nn.Sequential(
            nn.Conv3d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True)
        )
        self.unpool2 = nn.MaxUnpool3d(2, stride=2)

        self.dec1 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, num_classes, kernel_size=3, padding=1)
        )
        self.unpool1 = nn.MaxUnpool3d(2, stride=2)

        self.final_conv = nn.Conv3d(input_channels, num_classes, kernel_size=1)  # For 3D; use Conv2d for 2D

    def forward(self, x):
        print("Initial input size:", x.size())  # Debugging initial size

        # Encoder
        x1 = self.enc1(x)
        print("After enc1 size x1:", x1.size())  # Debugging size after enc1
        x1, idxs1 = self.pool1(x1)
        size1 = x1.size()  # Save the output size for later
        print("After pool1 size (size1) x1:", size1)  # Debugging size after pool1

        x2 = self.enc2(x1)
        print("After enc2 size x2:", x2.size())  # Debugging size after enc2
        x2, idxs2 = self.pool2(x2)
        size2 = x2.size()
        print("After pool2 size (size2) x2:", size2)  # Debugging size after pool2

        x3 = self.enc3(x2)
        print("After enc3 size x3:", x3.size())  # Debugging size after enc3
        x3, idxs3 = self.pool3(x3)
        size3 = x3.size()
        print("After pool3 size (size3) x3:", size3)  # Debugging size after pool3

        # Decoder
        print("Expected size before unpool3:", size3, "Current tensor size:", x3.size())
        print("Size before unpooling:", x3.size(), "Target unpooling size:", size3)
        # Decoding phase using interpolate for upsampling
        x3 = F.interpolate(x3, scale_factor=2, mode='trilinear', align_corners=False)  # scale_factor needs to match the pool
        x3 = self.dec3(x3)

        x2 = F.interpolate(x3, scale_factor=2, mode='trilinear', align_corners=False)
        x2 = self.dec2(x2)

        x1 = F.interpolate(x2, scale_factor=2, mode='trilinear', align_corners=False)
        x1 = self.dec1(x1)

        return x1
