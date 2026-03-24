"""
Deforestation Detection Model using U-Net Architecture
For SDG 13 (Climate Action) and SDG 15 (Life on Land)

This model uses a Siamese U-Net to detect changes between temporal satellite images
and identify deforested areas.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Import model and utilities
from model import UNet, CombinedLoss, calculate_iou, calculate_metrics

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# =====================================================================
# DATASET CLASS
# =====================================================================

class DeforestationDataset(Dataset):
    """
    Dataset for deforestation detection using paired satellite images
    """
    def __init__(self, csv_file, root_dir, transform=None, augment=False):
        self.data = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.augment = augment
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # Construct paths
        img1_path = os.path.join(self.root_dir, row['dir'], row['img_1'])
        img2_path = os.path.join(self.root_dir, row['dir'], row['img_2'])
        label_path = os.path.join(self.root_dir, row['label'].replace('\\', '/'))
        
        # Load images
        img1 = Image.open(img1_path).convert('RGB')
        img2 = Image.open(img2_path).convert('RGB')
        label = Image.open(label_path).convert('L')
        
        # Apply transforms
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
            
            # Resize and normalize label to binary (0 or 1)
            # Get the target size from the transformed image
            target_size = img1.shape[-2:]  # (H, W)
            label_transform = transforms.Compose([
                transforms.Resize(target_size),
                transforms.ToTensor()
            ])
            label = label_transform(label)
            label = (label > 0.5).float()
        
        # Concatenate the two images along channel dimension
        # This creates a 6-channel input (3 channels from each time period)
        combined_input = torch.cat([img1, img2], dim=0)
        
        return combined_input, label

# =====================================================================
# TRAINING FUNCTION
# =====================================================================

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    epoch_loss = 0
    epoch_iou = 0
    
    progress_bar = tqdm(dataloader, desc='Training')
    for inputs, targets in progress_bar:
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(inputs)
        
        loss = criterion(outputs, targets)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Calculate metrics
        iou = calculate_iou(outputs.detach(), targets.detach())
        
        epoch_loss += loss.item()
        epoch_iou += iou
        
        progress_bar.set_postfix({'loss': f'{loss.item():.4f}', 'iou': f'{iou:.4f}'})
    
    return epoch_loss / len(dataloader), epoch_iou / len(dataloader)

# =====================================================================
# VALIDATION FUNCTION
# =====================================================================

def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    val_loss = 0
    val_iou = 0
    all_metrics = {'precision': 0, 'recall': 0, 'f1': 0, 'accuracy': 0}
    
    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc='Validation')
        for inputs, targets in progress_bar:
            inputs, targets = inputs.to(device), targets.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            iou = calculate_iou(outputs, targets)
            metrics = calculate_metrics(outputs, targets)
            
            val_loss += loss.item()
            val_iou += iou
            
            for key in all_metrics:
                all_metrics[key] += metrics[key]
            
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}', 'iou': f'{iou:.4f}'})
    
    # Average metrics
    val_loss /= len(dataloader)
    val_iou /= len(dataloader)
    for key in all_metrics:
        all_metrics[key] /= len(dataloader)
    
    return val_loss, val_iou, all_metrics

# =====================================================================
# MAIN TRAINING SCRIPT
# =====================================================================

def main():
    # Hyperparameters
    BATCH_SIZE = 4
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 3  # Reduced from 50 for quick demonstration
    IMAGE_SIZE = 256  # Resize to 256x256 for faster training
    
    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = DeforestationDataset(
        csv_file='data/train.csv',
        root_dir='data/images',
        transform=transform
    )
    
    # Split training data into train and validation
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    # Use num_workers=0 for Windows compatibility (no multiprocessing issues)
    # On Linux/Mac, you can increase this to 2 or 4 for faster data loading
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"Training samples: {len(train_subset)}")
    print(f"Validation samples: {len(val_subset)}")
    
    # Initialize model
    print("\nInitializing U-Net model...")
    model = UNet(in_channels=6, out_channels=1).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Loss and optimizer
    criterion = CombinedLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    # Training history
    history = {
        'train_loss': [],
        'train_iou': [],
        'val_loss': [],
        'val_iou': [],
        'val_f1': []
    }
    
    best_val_iou = 0.0
    
    # Training loop
    print("\nStarting training...\n")
    for epoch in range(NUM_EPOCHS):
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
        print("-" * 50)
        
        # Train
        train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_iou, val_metrics = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_iou'].append(train_iou)
        history['val_loss'].append(val_loss)
        history['val_iou'].append(val_iou)
        history['val_f1'].append(val_metrics['f1'])
        
        # Print metrics
        print(f"\nTrain Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}")
        print(f"Val Precision: {val_metrics['precision']:.4f} | Val Recall: {val_metrics['recall']:.4f}")
        print(f"Val F1: {val_metrics['f1']:.4f} | Val Accuracy: {val_metrics['accuracy']:.4f}")
        
        # Save best model
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
                'val_metrics': val_metrics
            }, 'models/best_deforestation_model.pth')
            print(f"✓ Saved best model with IoU: {val_iou:.4f}")
        
        print()
    
    # Save final model
    torch.save({
        'epoch': NUM_EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history
    }, 'models/final_deforestation_model.pth')
    
    print("\n" + "="*50)
    print("Training completed!")
    print(f"Best validation IoU: {best_val_iou:.4f}")
    print("="*50)
    
    # Plot training history
    plot_training_history(history)
    
    return model, history

def plot_training_history(history):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot IoU
    axes[1].plot(history['train_iou'], label='Train IoU')
    axes[1].plot(history['val_iou'], label='Val IoU')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('IoU')
    axes[1].set_title('Training and Validation IoU')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('output/training_history.png', dpi=150, bbox_inches='tight')
    print("\n✓ Training history plot saved as 'output/training_history.png'")
    plt.close()

if __name__ == '__main__':
    model, history = main()
