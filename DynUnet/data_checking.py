import matplotlib.pyplot as plt
import torch

def visualize_input_and_segmentation(test_loader, model, device, epoch):
    model.eval()

    # Fetch one batch from the test loader
    inputs, labels = next(iter(test_loader))
    inputs = inputs.float().to(device)

    # Predict using the model
    with torch.no_grad():
        outputs = model(inputs)
        predictions = torch.sigmoid(outputs)> 0.5

    # Convert tensors back to numpy for visualization
    inputs_np = inputs.cpu().numpy()
    labels_np = labels.cpu().numpy()
    predictions_np = predictions.cpu().numpy()

    # For visualization, we take the first item in the batch
    # We also remove the channel dimension using squeeze
    input_img = inputs_np[0].squeeze()
    ground_truth = labels_np[0].squeeze()
    predicted_mask = predictions_np[0].squeeze()

    # Print min and max values for debugging
    print(f"Epoch {epoch}:")
    print("Input:", input_img.min(), input_img.max())
    print("Labels:", ground_truth.min(), ground_truth.max())
    print("Predictions:", predicted_mask.min(), predicted_mask.max())

    # Plotting
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(input_img[50], cmap='gray')
    axes[0].set_title('Original Image')

    axes[1].imshow(input_img[50], cmap='gray')
    axes[1].set_title('Original Image (again for comparison)')

    axes[2].imshow(ground_truth[50], cmap='gray')
    axes[2].set_title('Ground Truth')

    axes[3].imshow(predicted_mask[50], cmap='gray')
    axes[3].set_title('Predicted Segmentation')

    for ax in axes:
        ax.axis('off')

    plt.tight_layout()
    plt.show()
