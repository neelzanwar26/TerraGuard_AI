"""
Test script to verify all imports work correctly
Run this before training to ensure everything is set up properly
"""

print("="*60)
print("TESTING IMPORTS AND MODEL STRUCTURE")
print("="*60)

print("\n1. Testing basic imports...")
try:
    import torch
    import torchvision
    import numpy as np
    import pandas as pd
    from PIL import Image
    print("   ✓ Basic imports successful")
except ImportError as e:
    print(f"   ✗ Import error: {e}")
    print("   Please run: pip install -r requirements.txt")
    exit(1)

print("\n2. Testing model import...")
try:
    from model import UNet, CombinedLoss, calculate_iou, calculate_metrics
    print("   ✓ Model import successful")
    print("   Available classes/functions:")
    print("     - UNet")
    print("     - CombinedLoss") 
    print("     - calculate_iou")
    print("     - calculate_metrics")
except ImportError as e:
    print(f"   ✗ Import error: {e}")
    print("   Make sure model.py is in the same directory")
    exit(1)

print("\n3. Testing dataset import...")
try:
    from train_deforestation_model import DeforestationDataset
    print("   ✓ Dataset import successful")
except ImportError as e:
    print(f"   ✗ Import error: {e}")
    print("   Make sure train_deforestation_model.py is in the same directory")
    exit(1)

print("\n4. Creating model instance...")
try:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet(in_channels=6, out_channels=1).to(device)
    print(f"   ✓ Model created on {device}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

print("\n5. Testing forward pass...")
try:
    dummy_input = torch.randn(1, 6, 256, 256).to(device)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"   ✓ Forward pass successful")
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Output shape: {output.shape}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

print("\n6. Testing loss function...")
try:
    criterion = CombinedLoss()
    target = torch.randn(1, 1, 256, 256).to(device)
    target = (target > 0).float()
    loss = criterion(output, target)
    print(f"   ✓ Loss calculation successful")
    print(f"   Loss value: {loss.item():.4f}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

print("\n7. Testing metrics...")
try:
    iou = calculate_iou(output, target)
    metrics = calculate_metrics(output, target)
    print(f"   ✓ Metrics calculation successful")
    print(f"   IoU: {iou:.4f}")
    print(f"   F1-Score: {metrics['f1']:.4f}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

print("\n8. Testing dataset loading...")
try:
    import torchvision.transforms as transforms
    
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
    print(f"   Number of samples: {len(dataset)}")
    
    # Test loading one sample
    sample_input, sample_label = dataset[0]
    print(f"   Input shape: {sample_input.shape}")
    print(f"   Label shape: {sample_label.shape}")
    
    # Verify shapes match
    if sample_input.shape[-2:] == sample_label.shape[-2:]:
        print(f"   ✓ Shapes match ({sample_input.shape[-2]}×{sample_input.shape[-1]})")
    else:
        print(f"   ✗ Shape mismatch!")
        exit(1)
        
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

print("\n" + "="*60)
print("ALL TESTS PASSED! ✓")
print("="*60)
print("\nYour environment is properly configured!")
print("\nNext steps:")
print("  1. Run training: python train_deforestation_model.py")
print("  2. After training: python inference_deforestation.py")
print("\nExpected training time:")
print("  - GPU (RTX 3050): ~30-45 minutes")
print("  - CPU: ~4-6 hours")
print("="*60)
