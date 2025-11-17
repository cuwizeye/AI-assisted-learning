# Required libraries
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = "max_split_size_mb:100"
os.environ['KMP_DUPLICATE_LIB_OK']="True"
os.environ['CUDA_LAUNCH_BLOCKING']="1"
import random
import glob
import matplotlib.pyplot as plt
from dataset_patches import MyDataset
from dataset_patches import Custom3DAugmentation
from model_Vnet import VNet
import numpy as np
from PIL import Image
#from torchvision.transforms import ToPILImage, Resize, ToTensor
from monai.transforms import Compose, ScaleIntensity, RandRotate90, ToTensor
from torch.utils.data.sampler import SubsetRandomSampler
from balanced import BalancedBatchSampler
import pandas as pd
import torch
import torch.nn as nn
import imageio
from PIL import Image
from monai.losses import GeneralizedDiceLoss
from monai.losses.hausdorff_loss import HausdorffDTLoss
import nibabel as nib
from nilearn.image import resample_img
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import random_split
from plot_images import save_comparison
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from monai.transforms import (Compose,LoadImaged,RandZoomd,Rand3DElasticd,NormalizeIntensityd, Spacingd, SpatialPadd,RandFlipd,RandSpatialCropd,RandAffined,RandGaussianNoised,
                               ScaleIntensityd, RandRotate90d, ToTensord,RandAdjustContrastd)
import torch.multiprocessing as mp

from monai.networks.nets import BasicUNet, DynUNet
from monai.networks.layers import Norm

mp.set_sharing_strategy('file_system')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True  # Change here
        torch.backends.cudnn.benchmark = True      # Change here

EPOCHS = 10
LEARNING_RATE = 1e-4
VALIDATION_SPLIT = 0.2
SHUFFLE_DATASET = True
RANDOM_SEED = set_seed(10)
EARLY_STOPPING_PATIENCE =150
NUM_WORKERS =  8
BATCH_SIZE =  1
patch_z, patch_y, patch_x = 32,32,32
VISUALIZATION_FREQUENCY = 10  # Save visualizations every 10 batches
ACCUMULATION_STEPS = 48

def pad_to_multiple(tensor, multiple=16):  # Use 16 for typical DynUNet configurations
    dims = tensor.shape[-3:]  # Get spatial dimensions (depth, height, width)
    padded_dims = [(0, (multiple - dim % multiple) % multiple) for dim in dims]
    padding = [p for d in reversed(padded_dims) for p in d]  # Flatten padding
    return F.pad(tensor, padding, mode="constant", value=0)

def print_memory_usage():
    print(f"Allocated: {round(torch.cuda.memory_allocated(0) / 1024 ** 3, 1)} GB")
    print(f"Cached: {round(torch.cuda.memory_cached(0) / 1024 ** 3, 1)} GB")
# Function to calculate Intersection Over Union

def iou(predicted, target, epsilon=1e-7):
    threshold = 0.5
    predicted = (predicted > threshold).float()
    intersection = (predicted * target).sum()
    union = predicted.sum() + target.sum() - intersection
    return intersection / (union + epsilon)

# Function to calculate Dice Coefficient
def dice_coefficient(predicted, target):
    smooth = 1.0
    predicted = (predicted).float()  # Convert to binary after thresholding
    intersection = (predicted * target).sum()
    return (2. * intersection + smooth) / (predicted.sum() + target.sum() + smooth)

def precision_score(predicted, target, epsilon=1e-7):
    threshold = 0.5
    predicted = (predicted > threshold).float()
    true_positive = (predicted * target).sum()
    false_positive = (predicted * (1 - target)).sum()
    return true_positive / (true_positive + false_positive + epsilon)

def recall_score(predicted, target, epsilon=1e-7):
    threshold = 0.5
    predicted = (predicted > threshold).float()
    true_positive = (predicted * target).sum()
    false_negative = ((1 - predicted) * target).sum()
    return true_positive / (true_positive + false_negative + epsilon)

def f1_score(precision, recall, epsilon=1e-7):
    return 2 * (precision * recall) / (precision + recall + epsilon)


def initialize_model_and_training_components(model_name='DynUNet'):
    # Initialize the model
    if model_name == 'DynUNet':
        # Example configuration for DynUNet
        model = DynUNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=3,
            kernel_size=[3, 3, 3, 3, 3],
            strides=[1, 2, 2, 2, 2],
            upsample_kernel_size=[2, 2, 2, 2],
            norm_name="instance",
            deep_supervision=False,
        )

    else:
        raise ValueError(f"Model name {model_name} not recognized.")

    # He initialization for Conv3d and Linear layers
    for module in model.modules():
        if isinstance(module, (nn.Conv3d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')

    # Count and print number of parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Number of model parameters: {total_params}")

    # Define robust loss functions
    dice_loss = GeneralizedDiceLoss(to_onehot_y=True, softmax=True)
    #hausdorff_loss = HausdorffDistanceLoss(include_background=False, distance_metric='euclidean') incompatibility in dependeciesn related to monai package 
    hausdorff_loss = HausdorffDTLoss(
        to_onehot_y=True,
        softmax=True,
        include_background=False,
        batch=True,
        reduction='mean'
    )

    def combined_loss_function(outputs, targets):
        try:
            if torch.sum(targets) == 0:
                print("[Loss Warning] Empty label — using only Generalized Dice Loss.")
                return dice_loss(outputs, targets)

            print(f"[ COMBINED LOSS DEBUG] outputs: {outputs.shape}, targets: {targets.shape}")
            print(f"[ COMBINED LOSS DEBUG] target unique values: {torch.unique(targets)}")
            return dice_loss(outputs, targets) + 0.5 * hausdorff_loss(outputs, targets)
        except RuntimeError as e:
            print(f"[Loss Warning] Hausdorff skipped due to: {e}")
            return dice_loss(outputs, targets)

    # Define optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0)

    # Move to GPU if available
    if torch.cuda.is_available():
        model = model.cuda()

    return model, optimizer, combined_loss_function

def my_collate(batch):
    # Initialize lists to hold the original images and labels
    new_images = []
    new_labels = []

    # Find the max height and max width among all the images
    max_height = max([item['image'].shape[2] for item in batch])
    max_width = max([item['image'].shape[3] for item in batch])

    for item in batch:
        image = item['image']
        label = item['label']

        # Calculate padding for height and width
        padding_h = max_height - image.shape[2]
        padding_w = max_width - image.shape[3]

        # Create padding tuple
        padding = (0, padding_w, 0, padding_h)  # Assumes images are of shape (batch, channels, height, width)

        # Pad image and label
        padded_image = F.pad(image, padding)
        padded_label = F.pad(label, padding)

        # Append to list
        new_images.append(padded_image)
        new_labels.append(padded_label)

    # Stack padded images and labels into tensors
    stacked_images = torch.stack(new_images, dim=0)
    stacked_labels = torch.stack(new_labels, dim=0)

    return {'image': stacked_images, 'label': stacked_labels}


def prepare_datasets():

    # Directories for original data
    input_dir = "./data/inputs/cell_th/"
    target_dir = "./data/targets/two_class/"

    # Directories for downsampled data
    downsampled_input_dir = "./data/inputs_downsampled/cell_th"
    downsampled_target_dir = "./data/targets_downsampled/two_class"

    # Create directories if they don't exist
    if not os.path.exists(downsampled_input_dir):
        os.makedirs(downsampled_input_dir)
    if not os.path.exists(downsampled_target_dir):
        os.makedirs(downsampled_target_dir)

    # List files
    input_files = sorted(glob.glob(f"{input_dir}/*.nii"))
    target_files = sorted(glob.glob(f"{target_dir}/*.nii"))

    # Downsample input files
    for file_path in input_files:
        img = nib.load(file_path)
        resampled_img = resample_img(img,target_affine=np.eye(3)*3., interpolation='nearest')  # New voxel size
        save_path = os.path.join(downsampled_input_dir, os.path.basename(file_path))
        nib.save(resampled_img, save_path)

    # Downsample target files
    for file_path in target_files:
        img = nib.load(file_path)
        resampled_img = resample_img(img,target_affine=np.eye(3)*3., interpolation='nearest')   # New voxel size
        save_path = os.path.join(downsampled_target_dir, os.path.basename(file_path))
        nib.save(resampled_img, save_path)

    # Now, you can prepare the datasets using the downsampled data
    downsampled_input_files = sorted(glob.glob(f"{downsampled_input_dir}/*.nii"))
    downsampled_target_files = sorted(glob.glob(f"{downsampled_target_dir}/*.nii"))


    # Split the file lists into training and validation sets
    total_files = len(downsampled_input_files)
    train_size = int(0.8 * total_files)
    train_input_files = downsampled_input_files[:train_size]
    train_target_files = downsampled_target_files[:train_size]

    valid_input_files = downsampled_input_files[train_size:]
    valid_target_files = downsampled_target_files[train_size:]

    # Load a sample to determine dimensions
    sample_input = nib.load(downsampled_input_files[0]).get_fdata()
    max_z, max_y, max_x = sample_input.shape

    # 2. Create the dataset and apply transformations
    custom_pad_aug = Custom3DAugmentation(max_z, max_y, max_x)

    train_transforms = Compose([
        custom_pad_aug, # Apply custom padding
        #AsChannelFirstd(keys = ["image","label"], channel_dim = -1),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
        RandFlipd(keys=['image', 'label'], prob=0.1),
        RandGaussianNoised(keys=['image'], prob=0.1),
        RandAdjustContrastd(keys = ["image"], prob = 0.1),
        RandZoomd(keys = ["image","label"], prob=0.5, min_zoom=1, max_zoom=2),
        RandAffined(keys = ["image","label"], prob = 0.1),

    ])

    valid_transforms = Compose([
        custom_pad_aug, # Apply custom padding
        #AsChannelFirstd(keys = ["image","label"], channel_dim = -1),
        Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
    ])

    # Apply the combined transformations
    train_dataset = MyDataset(downsampled_input_files, downsampled_target_files, transform=train_transforms)
    valid_dataset = MyDataset(downsampled_input_files, downsampled_target_files, transform=valid_transforms)


   # 3. Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=False, collate_fn=my_collate)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=False)

    print("Length of train_dataset:", len(train_dataset))
    print("Length of valid_dataset:", len(valid_dataset))

    return train_loader, valid_loader

def save_predicted_image(predicted_mask, filename):
    # Convert PyTorch tensor to PIL image
    pil_img = transforms.ToPILImage()(predicted_mask)
    pil_img.save(filename)

def train_one_epoch(train_loader, model,combined_loss_function, optimizer, scaler, epoch, ACCUMULATION_STEPS=ACCUMULATION_STEPS, writer=None):
    model.train()
    total_loss, total_dice, total_iou, total_precision, total_recall, accumulated_loss = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    for i, batch in enumerate(train_loader):
        inputs = batch['image']
        targets = batch['label']

        # Debug: Print shapes
        print("Shape of inputs:", inputs.shape)
        print("Shape of targets:", targets.shape)

        inputs = pad_to_multiple(inputs, multiple=16)
        targets = pad_to_multiple(targets, multiple=16)

        print("Padded Input Shape:", inputs.shape)
        print("Padded Target Shape:", targets.shape)

        # Make sure the shapes match
        assert inputs.shape[2:] == targets.shape[1:], "Shape mismatch between input and target"

        #targets = targets.unsqueeze(1)

        # Debug: Check unique classes in targets
        unique_classes = torch.unique(targets)
        print(f"Unique classes in target: {unique_classes}")

        # If using GPU
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        inputs = inputs.float().to(device)
        targets = targets.to(device).long() # Make sure targets are long
        targets = torch.clamp(targets, max=3)  # Ensure targets are binary
        # Ensure target is long and has channel dim

        if targets.dim() == 4:  # (B, D, H, W)
            targets = targets.unsqueeze(1)  # → (B, 1, D, H, W)
        elif targets.dim() == 5 and targets.shape[1] == 0:
            raise ValueError(f"Target has 0 channels: shape = {targets.shape}")

        with autocast():
            outputs = model(inputs)
            print('############## outputs shape:',outputs.shape)

            # Check the target tensor for invalid values
            n_classes = outputs.size(1)  # Assuming outputs are in shape (batch_size, n_classes, ...)
            invalid_entries = (targets < 0) | (targets >= n_classes)
            if invalid_entries.any():
                print("Invalid target values: ", targets[invalid_entries])

            # Check output and target shape match before loss
            if targets.shape[0] != outputs.shape[0] or targets.shape[2:] != outputs.shape[2:]:
                raise ValueError(f"Target shape {targets.shape} is incompatible with output shape {outputs.shape}")


            loss = combined_loss_function(outputs, targets)/ ACCUMULATION_STEPS  # Scale loss for accumulation

            # Gradient scaling and backward pass
            scaler.scale(loss).backward()

            # Visual comparison
            probs = torch.nn.functional.softmax(outputs, dim=1)
            predicted_masks = torch.argmax(probs, dim=1)
            ground_truth = targets

            # Metrics calculation
            precision = precision_score(predicted_masks.detach(), targets.detach())
            recall = recall_score(predicted_masks.detach(), targets.detach())
            dice_val = dice_coefficient(predicted_masks.detach(), targets.detach())
            iou_val = iou(predicted_masks.detach(), targets.detach())

        total_precision += precision
        total_recall += recall
        total_loss += loss.item()* ACCUMULATION_STEPS  # Scale loss back
        total_dice += dice_val
        total_iou += iou_val

    # Check if there's a remainder and update model if there is
    if (i + 1) % ACCUMULATION_STEPS != 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        print(f"Applied the accumulated gradients for the last {((i + 1) % ACCUMULATION_STEPS)} batches.")


    # Visual comparison
    original = inputs
    save_comparison(original,predicted_masks.detach().cpu(), ground_truth.detach().cpu(), epoch, i)


    avg_precision = total_precision / len(train_loader)
    avg_recall = total_recall / len(train_loader)
    avg_f1 = f1_score(avg_precision, avg_recall)
    avg_train_loss = total_loss / len(train_loader)
    avg_train_dice = total_dice / len(train_loader)
    avg_train_iou = total_iou / len(train_loader)

    if writer:
        writer.add_scalar('Precision/train', avg_precision, epoch)
        writer.add_scalar('Recall/train', avg_recall, epoch)
        writer.add_scalar('F1/train', avg_f1, epoch)
        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Dice/train', avg_train_dice, epoch)
        writer.add_scalar('IoU/train', avg_train_iou, epoch)

    return avg_train_loss, avg_train_dice, avg_train_iou, avg_precision, avg_recall, avg_f1

def validate_one_epoch(valid_loader, model, combined_loss_function, epoch, writer=None):  # Added 'epoch' as an argument
    model.eval()
    total_loss, total_dice, total_iou, total_precision, total_recall = 0.0, 0.0, 0.0, 0.0, 0.0

    with torch.no_grad():

        for i, batch in enumerate(valid_loader):
            inputs = batch['image']
            targets = batch['label']

            # Debug: Print shapes
            print("Shape of inputs:", inputs.shape)
            print("Shape of targets:", targets.shape)

            inputs = pad_to_multiple(inputs, multiple=16)
            targets = pad_to_multiple(targets, multiple=16)

            print("Padded Input Shape:", inputs.shape)
            print("Padded Target Shape:", targets.shape)
            # If using GPU
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            inputs, targets = inputs.float(), targets.float()
            targets = targets.to(device).long() # Make sure targets are long
            targets = torch.clamp(targets, max=3)  # Ensure targets are binary

            if targets.dim() == 4:  # (B, D, H, W)
                targets = targets.unsqueeze(1)  # → (B, 1, D, H, W)
            elif targets.dim() == 5 and targets.shape[1] == 0:
                raise ValueError(f"Target has 0 channels: shape = {targets.shape}")


            unique_classes = torch.unique(targets)
            print(f"Unique classes in target validation: {unique_classes}")

            if torch.cuda.is_available():
                inputs = inputs.cuda()
                targets = targets.cuda()

            input_data = inputs.to(torch.float32)
            outputs = model(input_data)

            # Check output and target shape match before loss
            if targets.shape[0] != outputs.shape[0] or targets.shape[2:] != outputs.shape[2:]:
                raise ValueError(f"Target shape {targets.shape} is incompatible with output shape {outputs.shape}")

            loss = combined_loss_function(outputs, targets)

            # Calculate metrics
            predicted_masks = torch.argmax(outputs, dim=1)
            precision = precision_score(predicted_masks.detach(), targets.detach())
            recall = recall_score(predicted_masks.detach(), targets.detach())
            dice_val = dice_coefficient(predicted_masks, targets)
            iou_val = iou(predicted_masks, targets)

            total_precision += precision
            total_recall += recall
            total_loss += loss.item()
            total_dice += dice_val
            total_iou += iou_val

            # Place this in your validation loop to monitor
            print_memory_usage()

            # Save visualizations for the last batch
            if i == len(valid_loader) - 1:
                original = inputs
                ground_truth = targets
                save_comparison(original, predicted_masks.detach().cpu(), ground_truth.detach().cpu(), epoch, i)

                # Convert the first prediction in the batch to a numpy array
                prediction_numpy = predicted_masks[0].cpu().numpy()

                # Convert the numpy array to a compatible data type, e.g., float32
                prediction_numpy = prediction_numpy.astype(np.float32)

                # Create a NIfTI image from the numpy array
                img = nib.Nifti1Image(prediction_numpy, np.eye(4))

                # Save the NIfTI image
                nib.save(img, f'prediction_epoch{epoch}_batch{i}.nii')


            del inputs, outputs, predicted_masks
            torch.cuda.empty_cache()

    valid_avg_precision = total_precision / len(valid_loader)
    valid_avg_recall = total_recall / len(valid_loader)
    valid_avg_f1 = f1_score(valid_avg_precision, valid_avg_recall)
    valid_average_loss = total_loss / len(valid_loader)
    valid_average_dice = total_dice / len(valid_loader)
    valid_average_iou = total_iou / len(valid_loader)

    if writer:
        writer.add_scalar('Precision/validation', valid_avg_precision, epoch)
        writer.add_scalar('Recall/validation', valid_avg_recall, epoch)
        writer.add_scalar('F1/validation', valid_avg_f1, epoch)
        writer.add_scalar('Loss/validation', valid_average_loss, epoch)
        writer.add_scalar('Dice/validation', valid_average_dice, epoch)
        writer.add_scalar('IoU/validation', valid_average_iou, epoch)

    return valid_average_loss, valid_average_dice, valid_average_iou, valid_avg_precision, valid_avg_recall, valid_avg_f1


def plot_training_curves(train_losses, valid_losses, train_dices, valid_dices, train_ious, valid_ious, train_precision, valid_precision, train_recall, valid_recall, train_f1, valid_f1, epoch):
    plt.figure(figsize=(18, 10))

    metrics = [
        (train_losses, valid_losses, 'Loss'),
        (train_dices, valid_dices, 'Dice Coefficient'),
        (train_ious, valid_ious, 'IoU'),
        (train_precision, valid_precision, 'Precision'),
        (train_recall, valid_recall, 'Recall'),
        (train_f1, valid_f1, 'F1 Score')
    ]

    for i, (train_metric, valid_metric, title) in enumerate(metrics, 1):
        plt.subplot(2, 3, i)
        train_metric_cpu = np.array([x.cpu().numpy() if isinstance(x, torch.Tensor) else x for x in train_metric])
        valid_metric_cpu = np.array([x.cpu().numpy() if isinstance(x, torch.Tensor) else x for x in valid_metric])
        plt.plot(train_metric_cpu, label='Train')
        plt.plot(valid_metric_cpu, label='Validation')
        plt.title(title)
        plt.legend()

    plt.tight_layout()
    plt.savefig(f'training_curves_epoch_{epoch}.png')
    plt.close()  # Close the figure to free memory, especially useful when plotting many figures in a loop



def main():
    writer = SummaryWriter('runs/experiment_name')
    model, optimizer, combined_loss_function = initialize_model_and_training_components()
    train_loader, valid_loader = prepare_datasets()

    print("Length of train_loader:", len(train_loader))

    best_loss = float('inf')
    epochs_without_improvement = 0

    train_losses, valid_losses, train_dices, valid_dices, train_ious, valid_ious, train_precision, valid_precision, train_recall, valid_recall, train_f1, valid_f1 = [], [], [], [], [], [], [], [], [], [], [], []

    scaler = GradScaler()


    results_df = pd.DataFrame()

    # Training loop
    for epoch in range(EPOCHS):
        avg_train_loss, avg_train_dice, avg_train_iou, avg_train_precision, avg_train_recall, avg_train_f1 = train_one_epoch(train_loader, model, combined_loss_function, optimizer, scaler, epoch, writer=writer)
        avg_valid_loss, avg_valid_dice, avg_valid_iou, avg_valid_precision, avg_valid_recall, avg_valid_f1 = validate_one_epoch(valid_loader, model, combined_loss_function, epoch, writer=writer)

        train_losses.append(avg_train_loss)
        valid_losses.append(avg_valid_loss)
        train_dices.append(avg_train_dice)
        valid_dices.append(avg_valid_dice)
        train_ious.append(avg_train_iou)
        valid_ious.append(avg_valid_iou)
        train_precision.append(avg_train_precision)
        valid_precision.append(avg_valid_precision)
        train_recall.append(avg_train_recall)
        valid_recall.append(avg_valid_recall)
        train_f1.append(avg_train_f1)
        valid_f1.append(avg_valid_f1)

        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Dice/train', avg_train_dice, epoch)
        writer.add_scalar('IoU/train', avg_train_iou, epoch)
        writer.add_scalar('Precision/train', avg_train_precision, epoch)
        writer.add_scalar('Recall/train', avg_train_recall, epoch)
        writer.add_scalar('F1/train', avg_train_f1, epoch)

        writer.add_scalar('Loss/validation', avg_valid_loss, epoch)
        writer.add_scalar('Dice/validation', avg_valid_dice, epoch)
        writer.add_scalar('IoU/validation', avg_valid_iou, epoch)
        writer.add_scalar('Precision/validation', avg_valid_precision, epoch)
        writer.add_scalar('Recall/validation', avg_valid_recall, epoch)
        writer.add_scalar('F1/validation', avg_valid_f1, epoch)

        plot_training_curves(train_losses, valid_losses, train_dices, valid_dices, train_ious, valid_ious, train_precision, valid_precision, train_recall, valid_recall, train_f1, valid_f1, epoch)

        # Early stopping
        if avg_valid_loss < best_loss:
            best_loss = avg_valid_loss
            torch.save(model.state_dict(), 'best_model_th_preudonana.pth')
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print("Early stopping triggered.")
                break

        torch.cuda.empty_cache()  # Clear cache after saving model

        new_row = {
            'Epoch': epoch + 1,
            'Training Loss': avg_train_loss,
            'Training Dice': avg_train_dice,
            'Training IoU': avg_train_iou,
            'Training Precision': avg_train_precision,
            'Training Recall': avg_train_recall,
            'Training F1': avg_train_f1,
            'Validation Loss': avg_valid_loss,
            'Validation Dice': avg_valid_dice,
            'Validation IoU': avg_valid_iou,
            'Validation Precision': avg_valid_precision,
            'Validation Recall': avg_valid_recall,
            'Validation F1': avg_valid_f1
        }
        results_df = pd.concat([results_df, pd.DataFrame([new_row])], ignore_index=True)
        results_df.to_csv('training_results_th_pseudonana.csv', index=False)

    writer.close()

if __name__ == '__main__':
    main()