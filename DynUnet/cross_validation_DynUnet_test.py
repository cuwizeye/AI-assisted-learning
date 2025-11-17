# Required libraries
import matplotlib
matplotlib.use('Agg')  # Set globally for all matplotlib usage

import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = "max_split_size_mb:100"
os.environ['KMP_DUPLICATE_LIB_OK']="True"
os.environ['CUDA_LAUNCH_BLOCKING']="1"
import random
import glob
import time
import matplotlib.pyplot as plt
from dataset_patches import MyDataset
from dataset_patches import Custom3DAugmentation
from model_Vnet import VNet
import numpy as np
from torchvision.transforms import ToPILImage, Resize, ToTensor
from monai.transforms import Compose, ScaleIntensity, RandRotate90, ToTensor
from balanced import BalancedBatchSampler
import pandas as pd
import torch
import torch.nn as nn
import imageio
from PIL import Image
import nibabel as nib
from nilearn.image import resample_img
from torch.utils.data import DataLoader, SubsetRandomSampler
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import random_split
from plot_images import save_comparison
from sklearn.model_selection import KFold
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from monai.transforms import (Compose,LoadImaged,RandRotated,RandZoomd,Rand3DElasticd,NormalizeIntensityd, Spacingd, SpatialPadd,RandFlipd,RandSpatialCropd,RandAffined,RandGaussianNoised,
                               ScaleIntensityd, RandRotate90d, ToTensord,RandAdjustContrastd)
from torch.optim.lr_scheduler import LambdaLR

from monai.networks.nets import BasicUNet, DynUNet
from monai.networks.layers import Norm

import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')

# Create a folder for cross-validation outputs
cross_validation_dir = "./cross_validation_dynunet"
os.makedirs(cross_validation_dir, exist_ok=True)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# Constants
EPOCHS = 10
VALIDATION_SPLIT = 0.2
SHUFFLE_DATASET = True
RANDOM_SEED = 42
EARLY_STOPPING_PATIENCE = 50
NUM_WORKERS = 8
BATCH_SIZE = 2
ACCUMULATION_STEPS = 16
VISUALIZATION_FREQUENCY = 10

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

def initialize_model_and_training_components(model_name='DynUNet', max_lr=0.001, warmup_epochs=10):
    if model_name == 'DynUNet':
        model = DynUNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            kernel_size=[3, 3, 3, 3, 3],
            strides=[1, 2, 2, 2, 2],
            upsample_kernel_size=[2, 2, 2, 2],
            norm_name="instance",
            deep_supervision=False,
        )
    else:
        raise ValueError(f"Model name {model_name} not recognized.")

    # Initialize weights
    for module in model.modules():
        if isinstance(module, (nn.Conv3d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    # Optimizer and loss function
    class_weights = torch.tensor([1.0, 5.0]).to('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=max_lr, weight_decay=1e-4)

    # Warmup Scheduler
    def warmup_lr(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        return 1.0

    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_lr)

    # ReduceLROnPlateau Scheduler
    plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=True)

    # Move model to GPU if available
    if torch.cuda.is_available():
        model = model.cuda()

    return model, optimizer, criterion, {'warmup': warmup_scheduler, 'plateau': plateau_scheduler}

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
    input_dir = "./data/inputs/all_cell/"
    target_dir = "./data/targets/all_chl/"
    downsampled_input_dir = "./data/inputs_downsampled/"
    downsampled_target_dir = "./data/targets_downsampled/"

    os.makedirs(downsampled_input_dir, exist_ok=True)
    os.makedirs(downsampled_target_dir, exist_ok=True)

    input_files = sorted(glob.glob(f"{input_dir}/*.nii"))
    target_files = sorted(glob.glob(f"{target_dir}/*.nii"))

    downsampled_input_files = []
    downsampled_target_files = []

    # Downsample input files and save them
    for file_path in input_files:
        img = nib.load(file_path)
        resampled_img = resample_img(img, target_affine=np.eye(3) * 3.0, interpolation='nearest')
        save_path = os.path.join(downsampled_input_dir, os.path.basename(file_path))
        nib.save(resampled_img, save_path)
        downsampled_input_files.append(save_path)

    # Downsample target files and save them
    for file_path in target_files:
        img = nib.load(file_path)
        resampled_img = resample_img(img, target_affine=np.eye(3) * 3.0, interpolation='nearest')
        save_path = os.path.join(downsampled_target_dir, os.path.basename(file_path))
        nib.save(resampled_img, save_path)
        downsampled_target_files.append(save_path)

    # Create dataset
    dataset = MyDataset(downsampled_input_files, downsampled_target_files, transform=Compose([
        RandFlipd(keys=['image', 'label'], prob=0.5),
        RandZoomd(keys=['image', 'label'], min_zoom=0.8, max_zoom=1.2, prob=0.5),
        RandAdjustContrastd(keys=['image'], prob=0.3),
        RandAffined(keys=["image", "label"], prob=0.3),
        RandRotated(keys=["image", "label"], prob=0.3, range_x=30)
    ]))

    test_size = int(0.1 * len(dataset))
    train_size = len(dataset) - test_size
    train_val_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    return train_val_dataset, test_dataset

def train_one_epoch(train_loader, model, criterion, optimizer, scaler, epoch,ACCUMULATION_STEPS=ACCUMULATION_STEPS, writer=None):
    start_time = time.time()
    model.train()

    # Initialize metrics
    total_loss, total_dice, total_iou, total_precision, total_recall = 0.0, 0.0, 0.0, 0.0, 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    outputs =None

    try:

        for i , batch in enumerate(train_loader):
            inputs = batch['image'].float().to(device)
            targets = batch['label'].long().to(device)

            # Debug: Print shapes
            print("Shape of inputs:", inputs.shape)
            print("Shape of targets:", targets.shape)

            inputs = pad_to_multiple(inputs, multiple=16)
            targets = pad_to_multiple(targets, multiple=16)

            print("Padded Input Shape:", inputs.shape)
            print("Padded Target Shape:", targets.shape)

            # Make sure the shapes match
            assert inputs.shape[2:] == targets.shape[1:], "Shape mismatch between input and target"

            with autocast():
                outputs = model(inputs) # Forward pass in mixed precision
                loss = criterion(outputs, targets) / ACCUMULATION_STEPS # Scale loss for accumulation

            scaler.scale(loss).backward() # Accumulate gradients

            # Update weights after ACCUMULATION_STEPS or at the last batch
            if (i + 1) % ACCUMULATION_STEPS == 0 or (i + 1) == len(train_loader):
                
                # Clip gradients to prevent instability
                scaler.unscale_(optimizer)  # Unscale gradients before clipping
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                print(f"Clipped gradient norm: {total_norm:.4f}")

                # Optimizer step and scaler update
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

    except Exception as e:
        print(f"Error occured: {e}")

        # Ensure `outputs` is defined before using it
        if outputs is not None: 
            # Compute metrics
            probs = torch.nn.functional.softmax(outputs, dim=1)
            predicted_masks = torch.argmax(probs, dim=1)
            precision = precision_score(predicted_masks.detach(), targets.detach())
            recall = recall_score(predicted_masks.detach(), targets.detach())
            dice_val = dice_coefficient(predicted_masks.detach(), targets.detach())
            iou_val = iou(predicted_masks.detach(), targets.detach())

            # Accumulate metrics
            total_precision += precision
            total_recall += recall
            total_loss += loss.item() * ACCUMULATION_STEPS
            total_dice += dice_val
            total_iou += iou_val
        else:
            print("Skipping metric calculations due to uninitialized `outputs`.")

    # Averages for metrics
    avg_precision = total_precision / len(train_loader)
    avg_recall = total_recall / len(train_loader)
    avg_f1 = f1_score(avg_precision, avg_recall)
    avg_train_loss = total_loss / len(train_loader)
    avg_train_dice = total_dice / len(train_loader)
    avg_train_iou = total_iou / len(train_loader)

    end_time = time.time()
    # Log metrics
    if writer:
        writer.add_scalar('Time/Epoch Duration', end_time - start_time, epoch)
        writer.add_scalar('Precision/train', avg_precision, epoch)
        writer.add_scalar('Recall/train', avg_recall, epoch)
        writer.add_scalar('F1/train', avg_f1, epoch)
        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Dice/train', avg_train_dice, epoch)
        writer.add_scalar('IoU/train', avg_train_iou, epoch)

    return avg_train_loss, avg_train_dice, avg_train_iou, avg_precision, avg_recall, avg_f1

def validate_one_epoch(valid_loader, model, criterion, epoch, writer=None):  # Added 'epoch' as an argument
    start_time = time.time()  # Start time for validation epoch
    """Validate the model accross epochs"""
    model.eval()
    
    # Initialize metrics
    total_loss, total_dice, total_iou, total_precision, total_recall = 0.0, 0.0, 0.0, 0.0, 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ensure `outputs` is initialized
    outputs = None 

    with torch.no_grad():
        try:
            for i, batch in enumerate(valid_loader):
                inputs = batch['image'].float().to(device)
                targets = batch['label'].long().to(device)

                # Debug: Print shapes
                print("Shape of inputs:", inputs.shape)
                print("Shape of targets:", targets.shape)

                inputs = pad_to_multiple(inputs, multiple=16)
                targets = pad_to_multiple(targets, multiple=16)

                print("Padded Input Shape:", inputs.shape)
                print("Padded Target Shape:", targets.shape)

                with autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs.float(), targets) # Convert outputs back to float32 for loss

                # Calculate metrics
                predicted_masks = torch.argmax(outputs, dim=1)
                precision = precision_score(predicted_masks.detach(), targets.detach())
                recall = recall_score(predicted_masks.detach(), targets.detach())
                dice_val = dice_coefficient(predicted_masks.detach(), targets.detach())
                iou_val = iou(predicted_masks.detach(), targets.detach())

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
                    save_comparison(original, predicted_masks.detach().cpu(), ground_truth.detach().cpu(), epoch, i, save_dir=cross_validation_dir)

                    # Convert the first prediction in the batch to a numpy array
                    prediction_numpy = predicted_masks[0].cpu().numpy()

                    # Convert the numpy array to a compatible data type, e.g., float32
                    prediction_numpy = prediction_numpy.astype(np.float32)

                    # Create a NIfTI image from the numpy array
                    img = nib.Nifti1Image(prediction_numpy, np.eye(4))

                    # Saving the NIfTI image in the cross_validation directory
                    nib.save(img, os.path.join(cross_validation_dir, f'prediction_epoch{epoch}_batch{i}.nii'))

                del inputs, outputs, predicted_masks
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"Error occurred during validation: {e}")

            # Ensure `outputs` is defined before using it
            if outputs is not None:
                predicted_masks = torch.argmax(outputs, dim=1)
                precision = precision_score(predicted_masks.detach(), targets.detach())
                recall = recall_score(predicted_masks.detach(), targets.detach())
                dice_val = dice_coefficient(predicted_masks.detach(), targets.detach())
                iou_val = iou(predicted_masks.detach(), targets.detach())

                total_precision += precision
                total_recall += recall
                total_loss += loss.item()
                total_dice += dice_val
                total_iou += iou_val
            else:
                print("Skipping metric calculations due to uninitialized `outputs`.")

    # Averages for metrics
    valid_avg_precision = total_precision / len(valid_loader)
    valid_avg_recall = total_recall / len(valid_loader)
    valid_avg_f1 = f1_score(valid_avg_precision, valid_avg_recall)
    valid_average_loss = total_loss / len(valid_loader)
    valid_average_dice = total_dice / len(valid_loader)
    valid_average_iou = total_iou / len(valid_loader)

    # End time for the epoch
    end_time = time.time()

    # Calculate the duration of the epoch
    epoch_duration = end_time - start_time

    if writer:
        writer.add_scalar('Time/Validation Epoch Duration', epoch_duration, epoch)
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
    plt.savefig(os.path.join(cross_validation_dir,f'training_curves_epoch_{epoch}.png'))
    plt.close()  # Close the figure to free memory, especially useful when plotting many figures in a loop

def create_data_loaders(dataset, train_idx, valid_idx):
    """Create DataLoaders for training and validation based on indices."""
    train_sampler = SubsetRandomSampler(train_idx)
    valid_sampler = SubsetRandomSampler(valid_idx)

    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=NUM_WORKERS,pin_memory=False, collate_fn=my_collate)
    valid_loader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=valid_sampler, num_workers=NUM_WORKERS,pin_memory=False)

    return train_loader, valid_loader


def train_and_validate(fold, train_loader, valid_loader, scaler, writer, warmup_epochs=10):
    """Train and validate the model for one fold."""
    model, optimizer, criterion, schedulers = initialize_model_and_training_components(max_lr=0.01, warmup_epochs=warmup_epochs)
    best_loss = float('inf')
    early_stop_counter = 0

    # Ensure the directory for the current fold exists
    fold_dir = os.path.join(cross_validation_dir, f"fold_{fold + 1}")
    os.makedirs(fold_dir, exist_ok=True)

    # Store results in a DataFrame
    results_df = pd.DataFrame()

    for epoch in range(EPOCHS):
        start_time = time.time()  # Track epoch start time
        print(f"\n=== Epoch {epoch + 1}/{EPOCHS} ===")

        # Training over epochs
        avg_train_loss, avg_train_dice, avg_train_iou, avg_train_precision, avg_train_recall, avg_train_f1 = train_one_epoch(
            train_loader, model, criterion, optimizer, scaler, epoch, ACCUMULATION_STEPS=ACCUMULATION_STEPS, writer=writer
        )

        # Validation over epochs
        avg_valid_loss, avg_valid_dice, avg_valid_iou, avg_valid_precision, avg_valid_recall, avg_valid_f1 = validate_one_epoch(
            valid_loader, model, criterion, epoch, writer=writer
        )

        end_time = time.time()  # Track epoch end time
        epoch_duration = end_time - start_time
        print(f"Epoch {epoch + 1}: Duration = {epoch_duration:.2f} sec")

        # Learning rate scheduling
        if epoch < warmup_epochs:
            schedulers['warmup'].step()
        else:
            schedulers['plateau'].step(avg_valid_loss)

        # Early stopping
        if avg_valid_loss < best_loss:
            best_loss = avg_valid_loss
            model_path = os.path.join(fold_dir, f"best_model_fold_{fold + 1}.pth")
            save_model(model, fold_dir, fold + 1)
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping triggered for fold {fold + 1}.")
                break

        print(f"Epoch {epoch + 1}: Train Loss = {avg_train_loss:.4f}, Valid Loss = {avg_valid_loss:.4f}")
        # Log and save results for the current epoch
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

    # Save results to CSV in the cross_validation directory
    results_df.to_csv(os.path.join(cross_validation_dir, f'training_results_fold_{fold + 1}.csv'), index=False)
    torch.cuda.empty_cache()

def save_model(model, fold_dir, fold):
    """Save the best model for the current fold."""
    # Ensure the directory exists
    os.makedirs(fold_dir, exist_ok=True)
    model_path = os.path.join(fold_dir, f"best_model_fold_{fold}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Model for Fold {fold} saved at {model_path}")

def evaluate_all_folds(test_dataset, num_folds=3):
    """Evaluate all fold models on the independent test set using mixed precision."""
    test_loader = DataLoader(test_dataset, batch_size=1, num_workers=NUM_WORKERS)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Initialize a list to store metrics for each fold
    all_metrics = []

    for fold in range(num_folds):
        fold_dir = os.path.join(cross_validation_dir, f"fold_{fold + 1}")
        model_path = os.path.join(fold_dir, f"best_model_fold_{fold + 1}.pth")

        if not os.path.exists(model_path):
            print(f"Model for Fold {fold + 1} not found at {model_path}. Skipping.")
            continue

        print(f"Evaluating {model_path}")

        # Load the model for the current fold
        model = DynUNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=2,
            kernel_size=[3, 3, 3, 3, 3],
            strides=[1, 2, 2, 2, 2],
            upsample_kernel_size=[2, 2, 2, 2],
            norm_name="instance",
            deep_supervision=False,
        )
        try:
            model.load_state_dict(torch.load(model_path))
        except Exception as e:
            print(f"Error loading model for Fold {fold + 1}: {e}")
            continue

        model = model.to(device)
        model.eval()

        # Initialize metrics
        total_metrics = {"loss": 0.0, "dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}
        criterion = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                inputs, targets = batch['image'].float().to(device), batch['label'].to(device).long()

                inputs = pad_to_multiple(inputs, multiple=16)
                targets = pad_to_multiple(targets, multiple=16)

                with autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)

                # Loss and metrics calculation
                total_metrics["loss"] += loss.item()
                predicted_masks = torch.argmax(outputs, dim=1)
                total_metrics["dice"] += dice_coefficient(predicted_masks, targets)
                total_metrics["iou"] += iou(predicted_masks, targets)
                total_metrics["precision"] += precision_score(predicted_masks, targets)
                total_metrics["recall"] += recall_score(predicted_masks, targets)

        # Compute averages
        num_samples = len(test_loader)
        avg_metrics = {k: v / num_samples for k, v in total_metrics.items()}
        avg_metrics["f1"] = f1_score(avg_metrics["precision"], avg_metrics["recall"])
        avg_metrics["fold"] = fold + 1  # Add fold identifier

        # Store metrics for the current fold
        all_metrics.append(avg_metrics)

        # Print results for the current fold
        print(f"Metrics for Fold {fold + 1}:")
        for metric, value in avg_metrics.items():
            if metric != "fold":
                print(f"  {metric.capitalize()}: {value:.4f}")

    # Return all fold metrics
    return all_metrics


def main():
    """Main function to handle dataset preparation, k-fold training, and test evaluation."""
    set_seed(RANDOM_SEED)
    writer = SummaryWriter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Step 1: Prepare datasets
    print("Preparing datasets...")
    train_val_dataset, test_dataset = prepare_datasets()
    print(f"Training/Validation Dataset Size: {len(train_val_dataset)}")
    print(f"Test Dataset Size: {len(test_dataset)}")

    # Step 2: Set up K-Fold Cross-Validation
    kf = KFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    scaler = GradScaler()

    # Step 3: Train and validate with K-Fold
    print("Starting K-Fold Cross-Validation...")
    for fold, (train_idx, valid_idx) in enumerate(kf.split(range(len(train_val_dataset)))):
        print(f"\n=== Fold {fold + 1}/{kf.get_n_splits()} ===")

        # Create directory for this fold
        fold_dir = os.path.join(cross_validation_dir, f"fold_{fold + 1}")
        os.makedirs(fold_dir, exist_ok=True)

        # Create DataLoaders for the current fold
        train_loader, valid_loader = create_data_loaders(train_val_dataset, train_idx, valid_idx)

        # Train and validate for the current fold
        try:
            train_and_validate(fold, train_loader, valid_loader, scaler, writer)
        except Exception as e:
            print(f"Error during training for Fold {fold + 1}: {e}")
            continue  # Move to the next fold in case of errors

    # Step 4: Evaluate the final model on the independent test set
    print("\nEvaluating all fold models on the independent test set...")
    try:
        evaluate_all_folds(test_dataset, num_folds=3)  # Evaluate metrics for all saved fold models
    except Exception as e:
        print(f"Error during test set evaluation: {e}")

    # Close the writer
    writer.close()
    print("\nTraining and evaluation completed successfully!")

# Ensure this script runs properly when executed directly
if __name__ == '__main__':
    main()