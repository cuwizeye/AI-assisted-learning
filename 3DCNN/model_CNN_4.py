import torch
import torch.nn as nn
import torch.nn.functional as F

def resize_to_match(source, target):
    target_size = target.size()[2:]  # Extract spatial dimensions of target
    source_resized = F.interpolate(source, size=target_size, mode='trilinear', align_corners=True)
    return source_resized

class Simple3DCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=4):
        super(Simple3DCNN, self).__init__()
        
        # Define the 3D CNN layers for encoder
        self.enc_conv1 = nn.Conv3d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(32)
        self.enc_conv2 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(64)
        self.enc_conv3 = nn.Conv3d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm3d(128)
        self.enc_conv4 = nn.Conv3d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm3d(256)
        
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        
        # Define layers for decoder
        self.upconv1 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
        self.dec_conv1 = nn.Conv3d(256, 128, kernel_size=3, padding=1)  # Adjusted the in-channels to 256 (128 + 128)

        self.upconv2 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec_conv2 = nn.Conv3d(128, 64, kernel_size=3, padding=1)   # Adjusted the in-channels to 128 (64 + 64)

        self.upconv3 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec_conv3 = nn.Conv3d(64, 32, kernel_size=3, padding=1)    # Adjusted the in-channels to 64 (32 + 32)
        
        self.final_conv = nn.Conv3d(32, num_classes, kernel_size=1)     # Changed output channels to match num_classes
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Encoder
        x1 = self.relu(self.bn1(self.enc_conv1(x)))
        x2 = self.pool(x1)
        x2 = self.relu(self.bn2(self.enc_conv2(x2)))
        x3 = self.pool(x2)
        x3 = self.relu(self.bn3(self.enc_conv3(x3)))
        x4 = self.pool(x3)
        x4 = self.relu(self.bn4(self.enc_conv4(x4)))
        
        # Decoder with skip connections
        x5 = self.upconv1(x4)
        x5 = resize_to_match(x5, x3)
        x5 = torch.cat([x5, x3], dim=1)  # Concatenate along channels
        x5 = self.relu(self.dec_conv1(x5))

        x6 = self.upconv2(x5)
        x6 = resize_to_match(x6, x2)
        x6 = torch.cat([x6, x2], dim=1)  # Concatenate along channels
        x6 = self.relu(self.dec_conv2(x6))
        
        x7 = self.upconv3(x6)
        x7 = resize_to_match(x7, x1)
        x7 = torch.cat([x7, x1], dim=1)  # Concatenate along channels
        x7 = self.relu(self.dec_conv3(x7))
        
        # Final layer
        out = self.final_conv(x7)
        
        return out
