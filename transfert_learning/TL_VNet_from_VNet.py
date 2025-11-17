import glob
import os
import torch
import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
import matplotlib.pyplot as plt
from model_Vnet import VNet
from monai.networks.nets import BasicUNet, DynUNet
from monai.networks.layers import Norm



os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Only use GPU 0
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256"
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

# Example of how you would call this function in your data processing pipeline
data_dir = "./output_binned_3/data/"
label_dir = "./output_binned_3/chl/"
data_files = sorted(glob.glob(f"{data_dir}/*.nii"))
padded_data_dir = './padded_data/'
downsampled_data_dir = "./downsampled_data/"
downsampled_label_dir = "./downsampled_labels/"

# Create required directories
os.makedirs(padded_data_dir, exist_ok=True)
os.makedirs(downsampled_data_dir, exist_ok=True)
os.makedirs(downsampled_label_dir, exist_ok=True)

# Get file lists
input_files = sorted(glob.glob(f"{data_dir}/*.nii"))
target_files = sorted(glob.glob(f"{label_dir}/*.nii"))

def dice_score(pred, target):
    pred = pred.bool()
    target = target.bool()
    intersection = (pred & target).float().sum()
    return 2. * intersection / (pred.float().sum() + target.float().sum() + 1e-8)

# Function to downsample a NIfTI file
def downsample_nifti(file_path, output_dir, scale_factor=1/3, interpolation='linear'):
    img = nib.load(file_path)
    data = img.get_fdata()
    
    # Compute new shape
    new_shape = tuple(int(dim * scale_factor) for dim in data.shape)
    
    # Select interpolation method
    order = 3 if interpolation == 'linear' else 0  # 3 for intensity, 0 for labels
    downsampled_data = ndi.zoom(data, zoom=scale_factor, order=order)

    # Save the downsampled image
    save_path = os.path.join(output_dir, os.path.basename(file_path))
    nib.save(nib.Nifti1Image(downsampled_data.astype(np.float32), img.affine), save_path)
    print(f"Saved downsampled file: {save_path}")

# Downsample images and labels
for file in input_files:
    downsample_nifti(file, downsampled_data_dir, scale_factor=1/3, interpolation='linear')

for file in target_files:
    downsample_nifti(file, downsampled_label_dir, scale_factor=1/3, interpolation='nearest')

# Empty cache after downsampling
torch.cuda.empty_cache()
torch.cuda.ipc_collect()

# Function to pad volume to a target shape
def pad_volume(volume, target_shape):
    current_shape = volume.shape
    padding = [(0, max(0, t - c)) for t, c in zip(target_shape, current_shape)]
    
    # Apply padding equally on both sides (center the structure)
    padding = [(p[0] // 2, p[1] - p[0] // 2) for p in padding]
    
    padded_volume = np.pad(volume, padding, mode='constant', constant_values=0)
    return padded_volume

# Function to load, preprocess, and pad new 3D volume data
def load_and_preprocess(volume_path, target_shape=(128,128,128)):  # Updated target shape with padding
    img = nib.load(volume_path)
    volume = img.get_fdata()
    volume = (volume - volume.mean()) / volume.std()  # Normalize volume
    volume_padded = pad_volume(volume, target_shape)
    volume_tensor = torch.from_numpy(volume_padded).unsqueeze(0).unsqueeze(0).float()
    return volume_tensor, volume_padded, img.affine

# Load and preprocess new data
new_data = []
for path in data_files:
    try:
        data = load_and_preprocess(path)
        if len(data) != 3:
            raise ValueError(f"Expected 3 elements in the returned tuple, got {len(data)}")
        new_data.append(data)
        
        # Save the padded volume
        volume_tensor, volume_padded, affine = data
        # Construct the filename
        base_filename = os.path.basename(path)
        # Remove extension and add '_padded.nii'
        padded_filename = os.path.splitext(base_filename)[0] + '_padded.nii'
        padded_filepath = os.path.join(padded_data_dir, padded_filename)
        # Create NIfTI image and save
        padded_nifti = nib.Nifti1Image(volume_padded, affine)
        nib.save(padded_nifti, padded_filepath)
        
    except Exception as e:
        print(f"Error processing file {path}: {e}")

# Empty cache after data preprocessing
torch.cuda.empty_cache()
torch.cuda.ipc_collect()

# Ensure we have loaded the data correctly
for i, data in enumerate(new_data):
    print(f"Sample {i}: Tensor shape: {data[0].shape}, Padded Volume shape: {data[1].shape}, Affine shape: {data[2].shape}")

new_data_tensors = [data[0] for data in new_data]
original_volumes = [data[1] for data in new_data]
affine_matrices = [data[2] for data in new_data]

# Initialize the Vnet model
# If using GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#model = BasicUNet(spatial_dims=3, in_channels=1, out_channels=2).to(device)
model = VNet(in_channels=1, num_classes=2).to(device)

# If multiple GPUs are available, use DataParallel
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs!")
    model = torch.nn.DataParallel(model, device_ids=[0, 1]) # Wrap model for multi-GPU usage

model = model.to(device)  # Move model to GPU


# Load the pre-trained model weights (state dictionary)
#Test pretrained model weight from VNet, DynUnet, BasicUnet, Swin-Net individually saved on Bioimage archive with the link below:
# https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2407
model_path = './other_model/hybrid_model_fused.pth'
state_dict = torch.load(model_path, map_location=device)

# If trained without DataParallel, manually update the keys
new_state_dict = {}
for key, value in state_dict.items():
    new_key = f"module.{key}" if not key.startswith("module.") else key  # Add "module." if missing
    new_state_dict[new_key] = value

# Load the corrected state dict
model.load_state_dict(new_state_dict, strict=False)

# Set the model to evaluation mode
model.eval()

# Empty cache after model loading
torch.cuda.empty_cache()
torch.cuda.ipc_collect()
# Function to perform segmentation on new data
def predict_segmentation(model, data_tensor):

    device = next(model.parameters()).device  # Ensure input is on the same device as model
    data_tensor = data_tensor.to(device)  # Move input tensor to the same device as the model

    with torch.no_grad():
        output = model(data_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        predicted_segmentation = torch.argmax(probabilities, dim=1)
    return predicted_segmentation.squeeze(0).cpu().numpy()

TARGET_SHAPE = (128,128,128)

# Ensure tensors are resized properly
def ensure_tensor_shape(tensor, target_shape):
    current_shape = tensor.shape[-3:]
    if current_shape != target_shape:
        print(f"Resizing tensor from {current_shape} to {target_shape}")
        tensor = torch.nn.functional.interpolate(
            tensor, size=target_shape, mode='trilinear' if tensor.shape[1] == 1 else 'nearest'
        )
    return tensor

# Assuming you have some manually labeled new samples for fine-tuning
fine_tuning_data_paths = [
    './downsampled_data/binned_0cell1.nii',
    './downsampled_data/binned_cell3.nii',
    './downsampled_data/binned_pcell6.nii',
    './downsampled_data/binned_pcell15.nii',
    './downsampled_data/binned_pcell23.nii',
    './downsampled_data/binned_tcell4.nii'
]
fine_tuning_label_paths = [
    './downsampled_labels/binned_0cell1chl.nii',
    './downsampled_labels/binned_cell3chl.nii',
    './downsampled_labels/binned_pcell6chl.nii',
    './downsampled_labels/binned_pcell15chl.nii',
    './downsampled_labels/binned_pcell23chl.nii',
    './downsampled_labels/binned_tcell4chl.nii'
]

fine_tuning_data_tensors = []
fine_tuning_labels_tensors = []

# Load and preprocess fine-tuning data and labels
for data_path, label_path in zip(fine_tuning_data_paths, fine_tuning_label_paths):
    data_tensor, _, _ = load_and_preprocess(data_path, target_shape=TARGET_SHAPE)
    label_tensor, _, _ = load_and_preprocess(label_path, target_shape=TARGET_SHAPE)

    data_tensor = ensure_tensor_shape(data_tensor, TARGET_SHAPE)
    label_tensor = ensure_tensor_shape(label_tensor, TARGET_SHAPE)

    fine_tuning_data_tensors.append(data_tensor)
    fine_tuning_labels_tensors.append(label_tensor.long().squeeze(1))

# Combine fine-tuning data and labels into a single batch
fine_tuning_data_batch = torch.cat(fine_tuning_data_tensors, dim=0)
fine_tuning_labels_batch = torch.cat(fine_tuning_labels_tensors, dim=0)

# Map label values to the correct range (assuming binary classification)
fine_tuning_labels_batch[fine_tuning_labels_batch > 1] = 1

print("Unique values in fine-tuning labels after mapping:", np.unique(fine_tuning_labels_batch.numpy()))

# ==== Evaluate pretrained model BEFORE fine-tuning ====
model.eval()
sample_pred = predict_segmentation(model, fine_tuning_data_tensors[0])
plt.imshow(sample_pred[64], cmap='gray')
plt.title("Prediction before Fine-Tuning")
plt.axis('off')
plt.show()

# ==== OPTIONAL: Freeze encoder layers ====
# for name, param in model.named_parameters():
#     if "down_tr" in name:  # Adjust depending on your VNet module naming
#         param.requires_grad = False

# ==== Fine-tuning loop ====
fine_tuning_epochs =200000
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

best_loss = float('inf')  # For saving best model

for epoch in range(fine_tuning_epochs):
    model.train()
    optimizer.zero_grad()

    fine_tuning_data_batch = fine_tuning_data_batch.to(device)
    fine_tuning_labels_batch = fine_tuning_labels_batch.to(device)

    outputs = model(fine_tuning_data_batch)
    loss = criterion(outputs, fine_tuning_labels_batch)
    loss.backward()
    optimizer.step()

    print(f'[Epoch {epoch+1}/{fine_tuning_epochs}] Loss: {loss.item():.6f}')

    # Save best model
    if loss.item() < best_loss:
        best_loss = loss.item()
        torch.save(model.state_dict(), './fine_tuned_model.pth')
        print("\u2705 Best model saved.")

    # Validation every 100 epochs
    if (epoch + 1) % 100 == 0:
        model.eval()
        with torch.no_grad():
            val_output = model(fine_tuning_data_batch)
            val_pred = torch.argmax(torch.softmax(val_output, dim=1), dim=1)
            intersection = (val_pred & fine_tuning_labels_batch).float().sum()
            union = (val_pred | fine_tuning_labels_batch).float().sum()
            iou = intersection / union if union > 0 else torch.tensor(0.0)
            dice = dice_score(val_pred, fine_tuning_labels_batch)
            print(f"[Epoch {epoch+1}] IOU: {iou.item():.4f} | Dice: {dice.item():.4f}")

output_dir = './saved_results'
os.makedirs(output_dir, exist_ok=True)


# After loading the model, before fine-tuning:
baseline_pred = predict_segmentation(model, fine_tuning_data_tensors[0])

# After fine-tuning:
finetuned_pred = predict_segmentation(model, fine_tuning_data_tensors[0])

# Display both predictions side by side
mid_slice = baseline_pred.shape[0] // 2

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Before fine-tuning
axes[0].imshow(baseline_pred[mid_slice], cmap='gray')
axes[0].set_title('Before Fine-Tuning')
axes[0].axis('off')

# After fine-tuning
axes[1].imshow(finetuned_pred[mid_slice], cmap='gray')
axes[1].set_title('After Fine-Tuning')
axes[1].axis('off')

plt.tight_layout()

# Set the model back to evaluation mode
# Empty cache after fine-tuning
torch.cuda.empty_cache()
torch.cuda.ipc_collect()

model.eval()
# Perform segmentation on new data again
segmentation_results = [predict_segmentation(model, tensor) for tensor in new_data_tensors]


# Save and visualize input, label, and segmentation results
for i, (original_volume, segmentation, affine) in enumerate(zip(original_volumes, segmentation_results, affine_matrices)):
    # Save input, label, and segmentation as NIfTI files
    input_nifti_path = os.path.join(output_dir, f'input_{i+1}.nii')
    segmentation_nifti_path = os.path.join(output_dir, f'segmentation_{i+1}.nii')

    # Save input volume
    input_nifti = nib.Nifti1Image(original_volume, affine)
    nib.save(input_nifti, input_nifti_path)

    # Save segmentation
    segmentation = segmentation.astype(np.uint8)
    print('unique classe before saving segmentation',np.unique(segmentation))
    segmentation_nifti = nib.Nifti1Image(segmentation, affine)
    nib.save(segmentation_nifti, segmentation_nifti_path)

    # Visualization of middle slice for input and segmentation
    mid_slice = original_volume.shape[2] // 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Input volume
    axes[0].imshow(original_volume[:, :, mid_slice], cmap='gray')
    axes[0].set_title(f'Input Volume {i+1}')
    axes[0].axis('off')

    # Segmentation result
    axes[1].imshow(segmentation[:, :, mid_slice], cmap='gray')  
    axes[1].set_title(f'Segmentation {i+1}')
    axes[1].axis('off')

    # Save visualization
    comparison_path = os.path.join(output_dir, f'comparison_{i+1}.png')
    plt.tight_layout()
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close()

print(f"Results saved in: {output_dir}")
# Final memory cleanup
torch.cuda.empty_cache()
torch.cuda.ipc_collect()
