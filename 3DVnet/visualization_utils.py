import os
import matplotlib.pyplot as plt
import torch

def visualize_segmentation(test_loader, model, device):
    model.eval()

    batch = next(iter((test_loader)))
    inputs = batch['image']
    labels = batch['label']

    print("############################")
    print(inputs)
    inputs = inputs.to(dtype=torch.float32, device=device)

    # Predict using the model
    with torch.no_grad():
        outputs = model(inputs)
        predictions = torch.sigmoid(outputs)  # Threshold at 0.5 for binary segmentation

    # Convert tensors back to numpy for visualization
    inputs_np = inputs.cpu().numpy()
    labels_np = labels.cpu().numpy()
    predictions_np = predictions.cpu().numpy()

    ######################################
    # Debug 
    ######################################"""
    print(inputs_np.min(), inputs_np.max())
    print(labels_np.min(), labels_np.max())
    print(predictions_np.min(), predictions_np.max())

    # For visualization, we take the first item in the batch
    # We also remove the channel dimension using squeeze
    input_img = inputs_np[0].squeeze()
    input_img = input_img / 255.0
    ground_truth = labels_np[0].squeeze()
    predicted_mask = predictions_np[0].squeeze()

    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    slice_idx = 30  # or any other slice you want to visualize
    axes[0].imshow(input_img[slice_idx], cmap='gray')
    axes[0].set_title('Original Image')

    axes[1].imshow(ground_truth[slice_idx], cmap='gray')
    axes[1].set_title('Ground Truth')

    axes[2].imshow(predicted_mask[slice_idx], cmap='gray')
    axes[2].set_title('Predicted Segmentation')

    plt.tight_layout()
    if not os.path.exists('figures_segmentation'):
        os.makedirs('figures_segmentation')
    plt.savefig(f"figures_segmentation/figure.png")
    plt.close()
