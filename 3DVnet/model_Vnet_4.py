import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure the resize_to_match function correctly matches the spatial dimensions of tensors
def resize_to_match(source, target):
    target_size = target.size()[2:]  # Extract spatial dimensions of target
    source_resized = F.interpolate(source, size=target_size, mode='trilinear', align_corners=True)
    return source_resized

#PReLu1&2
# class VNetBlock(nn.Module):
#     def __init__(self, in_channels=1, out_channels=1):
#         super(VNetBlock, self).__init__()
#         self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
#         self.prelu1 = nn.PReLU()
#         self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
#         self.prelu2 = nn.PReLU()

#     def forward(self, x):
#         x = self.prelu1(self.conv1(x))
#         x = self.prelu2(self.conv2(x))
#         return x
class VNetBlock(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super(VNetBlock, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.prelu = nn.PReLU(num_parameters=out_channels)
        self.batch_norm = nn.BatchNorm3d(out_channels)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.batch_norm(x)
        x = self.prelu(x)
        return x

class VNet(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(VNet, self).__init__()
        
        # Encoder
        self.enc1 = VNetBlock(in_channels, 16)
        self.enc2 = VNetBlock(16, 32)
        self.enc3 = VNetBlock(32, 64)
        self.enc4 = VNetBlock(64, 128)

        # Decoder
        self.dec3 = VNetBlock(128 + 64, 64)
        self.dec2 = VNetBlock(64 + 32, 32)
        self.dec1 = VNetBlock(32 + 16, 16)
        
        # Upsampling
        self.upsample = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        
        # Final output layer
        self.final_conv = nn.Conv3d(16, num_classes, kernel_size=1)
        
    def forward(self, x):
        # Encoding path
        enc1 = self.enc1(x)
        enc2 = self.enc2(F.max_pool3d(enc1, 2))
        enc3 = self.enc3(F.max_pool3d(enc2, 2))
        enc4 = self.enc4(F.max_pool3d(enc3, 2))

        # Upsample and decode path
        enc4_up = F.interpolate(enc4, scale_factor=2, mode='trilinear', align_corners=True)
        enc4_resized = resize_to_match(enc4_up, enc3)
        dec3 = self.dec3(torch.cat([enc4_resized, enc3], dim=1))

        dec3_up = F.interpolate(dec3, scale_factor=2, mode='trilinear', align_corners=True)
        dec3_resized = resize_to_match(dec3_up, enc2)
        dec2 = self.dec2(torch.cat([dec3_resized, enc2], dim=1))

        dec2_up = F.interpolate(dec2, scale_factor=2, mode='trilinear', align_corners=True)
        dec2_resized = resize_to_match(dec2_up, enc1)
        dec1 = self.dec1(torch.cat([dec2_resized, enc1], dim=1))

        # Final convolution
        out = self.final_conv(dec1)
        return out
