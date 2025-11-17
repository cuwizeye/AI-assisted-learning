import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# Minimal decoder for Swin-based segmentation
class SimpleSwinDecoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(SimpleSwinDecoder, self).__init__()
        self.decode = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 7 → 14
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 14 → 28
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True),  # 28 → 224
            nn.Conv2d(64, out_channels, kernel_size=1)
        )

    def forward(self, x):
        return self.decode(x)

class Swin2DSegmentor(nn.Module):
    def __init__(self, model_name='swin_tiny_patch4_window7_224', out_channels=1):
        super(Swin2DSegmentor, self).__init__()
        self.encoder = timm.create_model(model_name, pretrained=True, features_only=True)
        self.decoder = SimpleSwinDecoder(in_channels=768, out_channels=1)
    def forward(self, x):
    	# Expecting input: (B, 3, H, W)
    	features = self.encoder(x)[-1]  # (B, H, W, C)
    	if features.shape[1] != 768:
    		# features is [B, H, W, C]    ^f^r convert to [B, C, H, W]
    		features = features.permute(0, 3, 1, 2)
    	assert features.shape[1] == 768, f"Unexpected shape after permute: {features.shape}"
    	out = self.decoder(features)    # Expecting input (B, 768, 7, 7)
    	return out

# Ensure resize matches 3D tensors
def resize_to_match(source, target):
    target_size = target.size()[2:]  # Extract spatial dimensions
    return F.interpolate(source, size=target_size, mode='trilinear', align_corners=True)

class VNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(VNetBlock, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.prelu = nn.PReLU(num_parameters=out_channels)
        self.batch_norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        return self.prelu(self.batch_norm(self.conv(x)))

class VNet(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(VNet, self).__init__()
        self.enc1 = VNetBlock(in_channels, 16)
        self.enc2 = VNetBlock(16, 32)
        self.enc3 = VNetBlock(32, 64)
        self.enc4 = VNetBlock(64, 128)

        self.dec3 = VNetBlock(128 + 64, 64)
        self.dec2 = VNetBlock(64 + 32, 32)
        self.dec1 = VNetBlock(32 + 16, 16)

        self.final_conv = nn.Conv3d(16, num_classes, kernel_size=1)

    def forward(self, x):
        enc1 = self.enc1(x)
        enc2 = self.enc2(F.max_pool3d(enc1, 2))
        enc3 = self.enc3(F.max_pool3d(enc2, 2))
        enc4 = self.enc4(F.max_pool3d(enc3, 2))

        dec3 = self.dec3(torch.cat([resize_to_match(F.interpolate(enc4, scale_factor=2, mode='trilinear', align_corners=True), enc3), enc3], dim=1))
        dec2 = self.dec2(torch.cat([resize_to_match(F.interpolate(dec3, scale_factor=2, mode='trilinear', align_corners=True), enc2), enc2], dim=1))
        dec1 = self.dec1(torch.cat([resize_to_match(F.interpolate(dec2, scale_factor=2, mode='trilinear', align_corners=True), enc1), enc1], dim=1))

        return self.final_conv(dec1)

class HybridSwinVNet(nn.Module):
    def __init__(self, num_input_channels=1, num_classes=2):
        super(HybridSwinVNet, self).__init__()
        self.swin2d = Swin2DSegmentor(out_channels=1)
        self.vnet = VNet(in_channels=num_input_channels + 1, num_classes=num_classes)

    def forward(self, x):
        # x shape: (B, C, D, H, W)
        b, c, d, h, w = x.shape
        swin_out_slices = []

        for i in range(d):
            slice_i = x[:, :, i, :, :]  # (B, C, H, W)
            slice_resized = F.interpolate(slice_i, size=(224, 224), mode="bilinear", align_corners=True)
            swin_input = slice_resized.repeat(1, 3, 1, 1)  # (B, 3, 224, 224)
            swin_out = self.swin2d(swin_input)
            swin_out_resized = F.interpolate(swin_out, size=(h, w), mode="bilinear", align_corners=True)
            swin_out_slices.append(swin_out_resized.unsqueeze(2))  # (B, 1, 1, H, W)

        swin_volume = torch.cat(swin_out_slices, dim=2)  # (B, 1, D, H, W)
        x_combined = torch.cat([x, swin_volume], dim=1)  # (B, C+1, D, H, W)
        return self.vnet(x_combined)
