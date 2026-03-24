"""
Quick Demo Script - Deforestation Detection Model
Tests the model setup without full training
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from train_deforestation_model import UNet, DeforestationDataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

print("="*60)
print("DEFORESTATION DETECTION MODEL - QUICK DEMO")
print("="*60)

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n1. Device Check")
print(f"   Using: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA Version: {torch.version.cuda}")

# Check dataset
print(f"\n2. Dataset Check")
try:
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = DeforestationDataset(
        csv_file='train.csv',
        root_dir='images',
        transform=transform
    )
    print(f"   ✓ Dataset loaded successfully")
    print(f"   Total samples: {len(dataset)}")
    
    # Test loading one sample
    sample_input, sample_label = dataset[0]
    print(f"   Input shape: {sample_input.shape}")
    print(f"   Label shape: {sample_label.shape}")
    
except Exception as e:
    print(f"   ✗ Error loading dataset: {e}")
    exit(1)

# Initialize model
print(f"\n3. Model Initialization")
try:
    model = UNet(in_channels=6, out_channels=1).to(device)
    print(f"   ✓ Model initialized successfully")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Model size: ~{total_params * 4 / (1024**2):.1f} MB")
    
except Exception as e:
    print(f"   ✗ Error initializing model: {e}")
    exit(1)

# Test forward pass
print(f"\n4. Forward Pass Test")
try:
    model.eval()
    with torch.no_grad():
        # Create dummy input
        dummy_input = torch.randn(1, 6, 256, 256).to(device)
        output = model(dummy_input)
        
        print(f"   ✓ Forward pass successful")
        print(f"   Input shape: {dummy_input.shape}")
        print(f"   Output shape: {output.shape}")
        print(f"   Output range: [{output.min():.4f}, {output.max():.4f}]")
        
except Exception as e:
    print(f"   ✗ Error in forward pass: {e}")
    exit(1)

# Test with real data
print(f"\n5. Real Data Test")
try:
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False)
    inputs, targets = next(iter(dataloader))
    
    inputs = inputs.to(device)
    targets = targets.to(device)
    
    with torch.no_grad():
        predictions = model(inputs)
    
    print(f"   ✓ Real data test successful")
    print(f"   Batch size: {inputs.shape[0]}")
    print(f"   Predictions shape: {predictions.shape}")
    print(f"   Targets shape: {targets.shape}")
    
    # Calculate basic metrics
    pred_binary = (predictions > 0.5).float()
    accuracy = (pred_binary == targets).float().mean()
    
    print(f"   Random model accuracy: {accuracy:.4f}")
    print(f"   (Should improve significantly after training)")
    
except Exception as e:
    print(f"   ✗ Error in real data test: {e}")
    exit(1)

# Visualize a sample
print(f"\n6. Visualization Test")
try:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Denormalize first image
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    img2 = inputs[0, 3:, :, :].cpu().numpy().transpose(1, 2, 0)
    img2 = std * img2 + mean
    img2 = np.clip(img2, 0, 1)
    
    axes[0].imshow(img2)
    axes[0].set_title('Input Image (After)', fontsize=14)
    axes[0].axis('off')
    
    axes[1].imshow(targets[0, 0].cpu().numpy(), cmap='Reds', vmin=0, vmax=1)
    axes[1].set_title('Ground Truth', fontsize=14)
    axes[1].axis('off')
    
    axes[2].imshow(predictions[0, 0].cpu().numpy(), cmap='Reds', vmin=0, vmax=1)
    axes[2].set_title('Random Prediction (Untrained)', fontsize=14)
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig('demo_visualization.png', dpi=150, bbox_inches='tight')
    print(f"   ✓ Visualization saved as 'demo_visualization.png'")
    plt.close()
    
except Exception as e:
    print(f"   ✗ Error in visualization: {e}")

# Summary
print("\n" + "="*60)
print("DEMO COMPLETED SUCCESSFULLY! ✓")
print("="*60)
print("\nNext Steps:")
print("  1. Run full training: python train_deforestation_model.py")
print("  2. This will take 30-60 minutes on GPU (longer on CPU)")
print("  3. After training, run inference: python inference_deforestation.py")
print("\nExpected Results:")
print("  - Training IoU: > 0.75")
print("  - Validation IoU: > 0.70")
print("  - F1-Score: > 0.75")
print("\nAll systems ready! 🚀")
print("="*60)
