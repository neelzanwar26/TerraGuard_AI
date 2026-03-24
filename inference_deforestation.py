"""
Inference Script for Deforestation Detection
Loads trained model and makes predictions on test data
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2

# Import model and utilities
from model import UNet, calculate_metrics, calculate_iou
from train_deforestation_model import DeforestationDataset

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# =====================================================================
# VISUALIZATION FUNCTIONS
# =====================================================================

def visualize_prediction(img1, img2, pred, target, save_path=None):
    """
    Visualize the prediction results
    
    Args:
        img1: First input image (before)
        img2: Second input image (after)
        pred: Predicted mask
        target: Ground truth mask
        save_path: Path to save the visualization
    """
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    # Denormalize images for display
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    img1_display = img1.cpu().numpy().transpose(1, 2, 0)
    img1_display = std * img1_display + mean
    img1_display = np.clip(img1_display, 0, 1)
    
    img2_display = img2.cpu().numpy().transpose(1, 2, 0)
    img2_display = std * img2_display + mean
    img2_display = np.clip(img2_display, 0, 1)
    
    pred_display = pred.cpu().numpy().squeeze()
    target_display = target.cpu().numpy().squeeze()
    
    # Display images
    axes[0].imshow(img1_display)
    axes[0].set_title('Before', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(img2_display)
    axes[1].set_title('After', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    axes[2].imshow(target_display, cmap='Reds', vmin=0, vmax=1)
    axes[2].set_title('Ground Truth', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    axes[3].imshow(pred_display, cmap='Reds', vmin=0, vmax=1)
    axes[3].set_title('Prediction', fontsize=14, fontweight='bold')
    axes[3].axis('off')
    
    # Overlay prediction on the 'after' image
    overlay = img2_display.copy()
    red_mask = np.zeros_like(overlay)
    red_mask[:, :, 0] = pred_display  # Red channel
    overlay = cv2.addWeighted(overlay, 0.7, red_mask, 0.3, 0)
    
    axes[4].imshow(overlay)
    axes[4].set_title('Overlay', fontsize=14, fontweight='bold')
    axes[4].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()

def create_comparison_grid(predictions, targets, images1, images2, num_samples=4):
    """Create a grid comparing multiple predictions"""
    num_samples = min(num_samples, len(predictions))
    
    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4*num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    for i in range(num_samples):
        # Denormalize image
        img2_display = images2[i].cpu().numpy().transpose(1, 2, 0)
        img2_display = std * img2_display + mean
        img2_display = np.clip(img2_display, 0, 1)
        
        pred = predictions[i].cpu().numpy().squeeze()
        target = targets[i].cpu().numpy().squeeze()
        
        # Calculate IoU for this sample
        iou = calculate_iou(predictions[i:i+1], targets[i:i+1])
        
        axes[i, 0].imshow(img2_display)
        axes[i, 0].set_title('Input Image (After)', fontsize=12)
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(target, cmap='Reds', vmin=0, vmax=1)
        axes[i, 1].set_title('Ground Truth', fontsize=12)
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(pred, cmap='Reds', vmin=0, vmax=1)
        axes[i, 2].set_title(f'Prediction (IoU: {iou:.3f})', fontsize=12)
        axes[i, 2].axis('off')
        
        # Difference map
        diff = np.abs(pred - target)
        axes[i, 3].imshow(diff, cmap='hot', vmin=0, vmax=1)
        axes[i, 3].set_title('Error Map', fontsize=12)
        axes[i, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig('output/prediction_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Saved comparison grid to 'output/prediction_comparison.png'")
    plt.close()

# =====================================================================
# INFERENCE FUNCTIONS
# =====================================================================

def load_model(model_path, device):
    """Load trained model"""
    print(f"Loading model from {model_path}...")
    
    model = UNet(in_channels=6, out_channels=1).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✓ Model loaded successfully")
    if 'val_iou' in checkpoint:
        print(f"  Model IoU: {checkpoint['val_iou']:.4f}")
    if 'val_metrics' in checkpoint:
        metrics = checkpoint['val_metrics']
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1-Score: {metrics['f1']:.4f}")
    
    return model

def predict_batch(model, dataloader, device, save_visualizations=True):
    """Run inference on a batch of data"""
    model.eval()
    
    all_predictions = []
    all_targets = []
    all_images1 = []
    all_images2 = []
    
    print("\nRunning inference...")
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(tqdm(dataloader)):
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Split concatenated input back into two images
            img1 = inputs[:, :3, :, :]
            img2 = inputs[:, 3:, :, :]
            
            outputs = model(inputs)
            
            all_predictions.append(outputs)
            all_targets.append(targets)
            all_images1.append(img1)
            all_images2.append(img2)
            
            # Save visualization for first few batches
            if save_visualizations and i < 3:
                for j in range(min(2, outputs.shape[0])):
                    visualize_prediction(
                        img1[j], img2[j], 
                        outputs[j], targets[j],
                        save_path=f'output/prediction_sample_{i}_{j}.png'
                    )
    
    # Concatenate all results
    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)
    images1 = torch.cat(all_images1, dim=0)
    images2 = torch.cat(all_images2, dim=0)
    
    return predictions, targets, images1, images2

def evaluate_model(predictions, targets):
    """Evaluate model performance"""
    print("\n" + "="*60)
    print("MODEL EVALUATION RESULTS")
    print("="*60)
    
    # Calculate overall metrics
    overall_iou = calculate_iou(predictions, targets)
    overall_metrics = calculate_metrics(predictions, targets)
    
    print(f"\nOverall Metrics:")
    print(f"  IoU (Intersection over Union): {overall_iou:.4f}")
    print(f"  Precision: {overall_metrics['precision']:.4f}")
    print(f"  Recall: {overall_metrics['recall']:.4f}")
    print(f"  F1-Score: {overall_metrics['f1']:.4f}")
    print(f"  Accuracy: {overall_metrics['accuracy']:.4f}")
    
    # Calculate per-sample metrics
    print(f"\nPer-sample statistics:")
    sample_ious = []
    for i in range(len(predictions)):
        iou = calculate_iou(predictions[i:i+1], targets[i:i+1])
        sample_ious.append(iou)
    
    print(f"  Mean IoU: {np.mean(sample_ious):.4f} ± {np.std(sample_ious):.4f}")
    print(f"  Median IoU: {np.median(sample_ious):.4f}")
    print(f"  Min IoU: {np.min(sample_ious):.4f}")
    print(f"  Max IoU: {np.max(sample_ious):.4f}")
    
    # IoU distribution
    print(f"\nIoU Distribution:")
    print(f"  IoU > 0.9: {sum(iou > 0.9 for iou in sample_ious)} samples")
    print(f"  IoU > 0.8: {sum(iou > 0.8 for iou in sample_ious)} samples")
    print(f"  IoU > 0.7: {sum(iou > 0.7 for iou in sample_ious)} samples")
    print(f"  IoU > 0.5: {sum(iou > 0.5 for iou in sample_ious)} samples")
    
    return overall_metrics, sample_ious

# =====================================================================
# MAIN INFERENCE SCRIPT
# =====================================================================

def main():
    # Configuration
    MODEL_PATH = 'models/best_deforestation_model.pth'
    IMAGE_SIZE = 256
    BATCH_SIZE = 4
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found!")
        print("Please train the model first using train_deforestation_model.py")
        return
    
    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load test dataset
    print("Loading test dataset...")
    test_dataset = DeforestationDataset(
        csv_file='data/test.csv',
        root_dir='data/images',
        transform=transform
    )
    
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"Test samples: {len(test_dataset)}")
    
    # Load model
    model = load_model(MODEL_PATH, device)
    
    # Run inference
    predictions, targets, images1, images2 = predict_batch(
        model, test_loader, device, save_visualizations=True
    )
    
    # Evaluate
    metrics, sample_ious = evaluate_model(predictions, targets)
    
    # Create comparison grid
    create_comparison_grid(predictions, targets, images1, images2, num_samples=6)
    
    # Save results
    results = {
        'overall_metrics': metrics,
        'sample_ious': sample_ious
    }
    
    torch.save(results, 'output/inference_results.pth')
    print("\n✓ Inference results saved to 'output/inference_results.pth'")
    
    print("\n" + "="*60)
    print("INFERENCE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files:")
    print("  - prediction_sample_*.png (individual predictions)")
    print("  - prediction_comparison.png (comparison grid)")
    print("  - inference_results.pth (detailed results)")

if __name__ == '__main__':
    main()
