# Required libraries
import matplotlib
matplotlib.use('Agg')  # Set globally for all matplotlib usage

import glob
import os
import torch
import glob
import os
import torch
import numpy as np
import random
import matplotlib.pyplot as plt
from skimage.transform import resize
from torch.utils.data import Dataset
from monai.transforms import (Compose,LoadImaged,Rand3DElasticd,NormalizeIntensityd, Spacingd, SpatialPadd,RandFlipd,RandSpatialCropd,RandAffined,RandGaussianNoised,
                               ScaleIntensityd, RandRotate90d, ToTensord)

import monai.transforms as transforms
import nibabel as nib

def compute_padded_size(original_size, patch_size):
    remainder = original_size % patch_size
    if remainder == 0:
        return original_size
    return original_size + patch_size - remainder

class Custom3DAugmentation():
    def __init__(self, max_z, max_y, max_x):
        self.max_z = max_z
        self.max_y = max_y
        self.max_x = max_x

        patch_z, patch_y, patch_x = 64,64,64

        desired_z = compute_padded_size(max_z, patch_z)
        desired_y = compute_padded_size(max_y, patch_y)
        desired_x = compute_padded_size(max_x, patch_x)

        self.pad_values = (desired_z - self.max_z, 
                           desired_y - self.max_y, 
                           desired_x - self.max_x)

    def __call__(self, sample):

        image, label = sample['image'], sample['label']
        padded_image = np.pad(image, ((0, self.pad_values[0]), (0, self.pad_values[1]), (0, self.pad_values[2])))
        padded_label = np.pad(label, ((0, self.pad_values[0]), (0, self.pad_values[1]), (0, self.pad_values[2])))

        sample['image'] = padded_image
        sample['label'] = padded_label

        print(f"Image shape: {sample['image'].shape}")
        print(f"Label shape: {sample['label'].shape}")

        print(f"Before padding: Image shape {sample['image'].shape}, Label shape {sample['label'].shape}")

        assert sample['image'].shape == sample['label'].shape, f"Image and label dimensions do not match: {sample['image'].shape} vs {sample['label'].shape}"
        
        print(f"After padding: Image shape {sample['image'].shape}, Label shape {sample['label'].shape}")
        return sample

val_transforms = Compose([
    Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
])

class MyDataset(Dataset):
    def __init__(self, input_files, target_files, transform=None, custom_augmentation=None, label_transform=None):
        self.input_files = sorted(input_files)
        self.target_files = sorted(target_files)
        self.transform = transform
        self.custom_augmentation = custom_augmentation
        self.label_transform = label_transform
        self.labels_cache = {}  # Initialize the labels cache dictionary

        # Compute the maximum dimensions
        self.max_z, self.max_y, self.max_x = 0, 0, 0
        for file in self.input_files:
            volume = nib.load(file).get_fdata()
            if volume.shape[0] > self.max_z: self.max_z = volume.shape[0]
            if volume.shape[1] > self.max_y: self.max_y = volume.shape[1]
            if volume.shape[2] > self.max_x: self.max_x = volume.shape[2]


    def __getitem__(self, idx):
        if isinstance(idx, (list, torch.Tensor)):
            return [self._get_single_item(i) for i in idx]
        return self._get_single_item(idx)

        
    def visualize_sample(self, image, label):
        slice_idx = image.shape[2] // 2  # take the middle slice for visualization
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        plt.imshow(image[:, :, slice_idx], cmap='gray')
        plt.title("Image")
        
        plt.subplot(1, 2, 2)
        plt.imshow(label[:, :, slice_idx], cmap='jet')
        plt.title("Label")

        if not os.path.exists('dataset_test'):
            os.makedirs('dataset_test')
        plt.savefig(f"dataset_test/figure_test.png")
        plt.close()

    def _get_single_item(self, i):

        input_volume = nib.load(self.input_files[i]).get_fdata()
        target_volume = nib.load(self.target_files[i]).get_fdata()

        input_volume = resize(input_volume, (self.max_z, self.max_y, self.max_x), order=1, mode='reflect', anti_aliasing=True)
        target_volume = resize(target_volume, (self.max_z, self.max_y, self.max_x), order=0, mode='reflect', anti_aliasing=False)

        print(f"Input Volume Shape: {input_volume.shape}, Type: {type(input_volume)}")
        print(f"Target Volume Shape: {target_volume.shape}, Type: {type(target_volume)}")

        sample = {'image': input_volume, 'label': target_volume}

        # Apply custom padding
        if self.custom_augmentation:
            sample = self.custom_augmentation(sample)

        # Visualization after augmentation
        if self.transform: 
            sample = self.transform(sample)

        if self.label_transform:
            # Apply label-specific transformation here
            sample['label'] = self.label_transform(sample['label'])

        print(f"Post-Augmentation Image Shape: {sample['image'].shape}")
        print(f"Post-Augmentation Label Shape: {sample['label'].shape}")

        if self.transform and random.random() < 0.05:  # 5% chance to visualize
            self.visualize_sample(input_volume, target_volume)

        # After augmentation, add a new axis to image for the channel
        sample['image'] = np.expand_dims(sample['image'], axis=0)

        # Convert to tensor
        sample = ToTensord(keys=['image', 'label'])(sample)

        return {'image': sample['image'], 'label': sample['label']}


    def __len__(self):
        return len(self.input_files)

    def get_label(self, idx):
        # Cache labels on-the-fly
        if idx not in self.labels_cache:
            self.labels_cache[idx] = 1 if np.any(nib.load(self.target_files[idx]).get_fdata()) else 0
        return self.labels_cache[idx]

