# Required libraries
import matplotlib
matplotlib.use('Agg')  # Set globally for all matplotlib usage

import matplotlib.pyplot as plt
import os
import numpy as np

def save_comparison(original, predicted, ground_truth, epoch, batch_idx):
    fig, axarr = plt.subplots(1, 3, figsize=(15, 5))

    original = original[0].squeeze().cpu().numpy()
    predicted = predicted[0].squeeze().cpu().numpy()
    ground_truth = ground_truth[0].squeeze().cpu().numpy()

    # Dynamic slice selection based on volume depth
    slice_idx = original.shape[0] // 2  # Middle slice

    axarr[0].imshow(original[slice_idx], cmap='gray')
    axarr[1].imshow(ground_truth[slice_idx], cmap='gray')
    axarr[2].imshow(predicted[slice_idx], cmap='gray')

    axarr[0].set_title("Original")
    axarr[1].set_title("Ground Truth")
    axarr[2].set_title("Predicted")
    
    for ax in axarr:
        ax.axis('off')

    plt.tight_layout()

    if not os.path.exists('comparisons'):
        os.makedirs('comparisons')
    plt.savefig(f"comparisons/epoch_{epoch}_batch_{batch_idx}.png")
    plt.close()
