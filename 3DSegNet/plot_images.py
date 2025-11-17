import os
import matplotlib 
matplotlib.use('agg') 
import matplotlib.pyplot as plt 
import numpy as np
from pathlib import Path

def get_middle_slice(tensor):
    # Ensure there's at least one slice to display
    if tensor.shape[0] > 0:
        return tensor[tensor.shape[0] // 2]
    return tensor[0]  # Default to the first slice if dimension size is unexpectedly zero

def save_comparison(original, predicted, ground_truth, epoch, batch_idx):
    fig, axarr = plt.subplots(1, 3, figsize=(15, 5))

    # Select the middle slice from each tensor
    original_slice = get_middle_slice(original[0].squeeze()).cpu().numpy()
    predicted_slice = get_middle_slice(predicted[0].squeeze()).cpu().numpy()
    ground_truth_slice = get_middle_slice(ground_truth[0].squeeze()).cpu().numpy()

    axarr[0].imshow(original_slice, cmap='gray')
    axarr[1].imshow(ground_truth_slice, cmap='gray')
    axarr[2].imshow(predicted_slice, cmap='gray')

    axarr[0].set_title("Original")
    axarr[1].set_title("Ground Truth")
    axarr[2].set_title("Predicted")
    
    for ax in axarr:
        ax.axis('off')

    plt.tight_layout()

    save_path = Path('comparisons')
    save_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path / f"epoch_{epoch}_batch_{batch_idx}.png")
    plt.close()
