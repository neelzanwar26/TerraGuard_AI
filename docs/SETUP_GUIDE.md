# 🚀 Complete Setup Guide - Deforestation Detection Model

## Step-by-Step Installation

### Step 1: System Prerequisites

**Required Software:**
- Python 3.8 or higher
- pip (Python package manager)
- CUDA Toolkit 11.7+ (for GPU support - optional but recommended)

**Check your Python version:**
```bash
python --version
# Should show Python 3.8.x or higher
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv deforest_env

# Activate virtual environment
# On Windows:
deforest_env\Scripts\activate

# On Linux/Mac:
source deforest_env/bin/activate
```

### Step 3: Install PyTorch

**For GPU (NVIDIA CUDA):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**For CPU only:**
```bash
pip install torch torchvision
```

**Verify installation:**
```bash
python -c "import torch; print(f'PyTorch {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Step 4: Install Other Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- numpy
- pandas
- Pillow (PIL)
- matplotlib
- scikit-learn
- tqdm
- opencv-python

### Step 5: Verify Installation

```bash
python demo.py
```

Expected output:
```
============================================================
DEFORESTATION DETECTION MODEL - QUICK DEMO
============================================================

1. Device Check
   Using: cuda / cpu
   ...

DEMO COMPLETED SUCCESSFULLY! ✓
```

---

## 🎯 Quick Start Guide

### Option A: Quick Training (5 epochs)

For a quick test:

```bash
# Edit train_deforestation_model.py
# Change: NUM_EPOCHS = 5

python train_deforestation_model.py
```

Expected time: 5-10 minutes on GPU, 30-60 minutes on CPU

### Option B: Full Training (50 epochs)

For best results:

```bash
python train_deforestation_model.py
```

Expected time: 30-60 minutes on GPU, 4-8 hours on CPU

### Option C: Small Dataset Test

For testing on limited hardware:

```bash
# Edit train_deforestation_model.py
# Change:
#   BATCH_SIZE = 2
#   IMAGE_SIZE = 128
#   NUM_EPOCHS = 10

python train_deforestation_model.py
```

Expected time: 10-15 minutes on GPU, 1-2 hours on CPU

---

## 📊 Training Progress

### What to Expect

**Epoch 1:**
- Loss: ~0.6-0.7
- IoU: ~0.2-0.3
- (Model is learning)

**Epoch 10:**
- Loss: ~0.3-0.4
- IoU: ~0.5-0.6
- (Model improving)

**Epoch 30-50:**
- Loss: ~0.15-0.25
- IoU: ~0.70-0.80
- (Model converged)

### Training Output Example

```
Epoch 1/50
--------------------------------------------------
Training: 100%|████████| 60/60 [01:23<00:00]
Validation: 100%|████████| 15/15 [00:12<00:00]

Train Loss: 0.6234 | Train IoU: 0.2456
Val Loss: 0.5891 | Val IoU: 0.2789
Val Precision: 0.3456 | Val Recall: 0.4123
Val F1: 0.3756 | Val Accuracy: 0.7234
✓ Saved best model with IoU: 0.2789

Epoch 2/50
...
```

---

## 🔍 Running Inference

After training completes:

```bash
python inference_deforestation.py
```

### Output Files

1. **prediction_sample_0_0.png** - First prediction visualization
2. **prediction_sample_0_1.png** - Second prediction visualization
3. **prediction_comparison.png** - Grid of all predictions
4. **inference_results.pth** - Detailed metrics

### Reading Results

```python
import torch

# Load results
results = torch.load('inference_results.pth')

# Overall metrics
print(results['overall_metrics'])
# Output: {'precision': 0.85, 'recall': 0.82, 'f1': 0.83, 'accuracy': 0.92}

# Per-sample IoU scores
print(results['sample_ious'])
# Output: [0.78, 0.82, 0.75, ...]
```

---

## 🎨 Understanding Visualizations

### Individual Prediction (5 panels)

```
┌──────────┬──────────┬──────────┬──────────┬──────────┐
│  Before  │  After   │  Ground  │Prediction│ Overlay  │
│  Image   │  Image   │  Truth   │          │          │
└──────────┴──────────┴──────────┴──────────┴──────────┘
```

- **Before:** Satellite image at time T1
- **After:** Satellite image at time T2
- **Ground Truth:** Manual annotation (red = deforested)
- **Prediction:** Model output (red = predicted deforestation)
- **Overlay:** Prediction overlaid on "after" image

### Comparison Grid

```
┌────────┬────────┬────────┬────────┐
│ Input  │ Truth  │  Pred  │ Error  │
│ Image  │  Mask  │  Mask  │  Map   │
├────────┼────────┼────────┼────────┤
│   1    │   1    │   1    │   1    │
│   2    │   2    │   2    │   2    │
│   3    │   3    │   3    │   3    │
│  ...   │  ...   │  ...   │  ...   │
└────────┴────────┴────────┴────────┘
```

- **Error Map:** Shows where predictions differ from ground truth
  - Dark = Good prediction
  - Bright = Poor prediction

---

## 🔧 Troubleshooting

### Issue 1: Out of Memory (OOM)

**Error:**
```
RuntimeError: CUDA out of memory
```

**Solution:**
```python
# In train_deforestation_model.py, reduce:
BATCH_SIZE = 1  # or 2
IMAGE_SIZE = 128  # or 192
```

### Issue 2: Slow Training

**Symptoms:**
- Each epoch takes > 10 minutes on GPU
- Training seems stuck

**Solutions:**
1. Reduce batch size
2. Use smaller image size
3. Reduce number of workers: `num_workers=0`
4. Check GPU utilization: `nvidia-smi`

### Issue 3: Model Not Learning

**Symptoms:**
- Loss stays constant
- IoU doesn't improve
- Accuracy stuck at ~50%

**Solutions:**
1. Check data loading: `python demo.py`
2. Verify labels are binary (0 or 1)
3. Try lower learning rate: `LEARNING_RATE = 0.0001`
4. Increase training epochs: `NUM_EPOCHS = 100`

### Issue 4: Poor Predictions

**Symptoms:**
- Training IoU is good but validation IoU is poor
- Model predicts all zeros or all ones

**Solutions:**
1. **Overfitting:** Add dropout or reduce model size
2. **Class imbalance:** Check class distribution
3. **Data quality:** Verify annotations are correct

### Issue 5: File Not Found

**Error:**
```
FileNotFoundError: train.csv not found
```

**Solution:**
```bash
# Verify you're in the correct directory
ls -la
# Should show: train.csv, test.csv, images/

# If not, navigate to correct directory
cd path/to/deforestation-detection
```

---

## 💡 Tips for Best Results

### 1. Data Augmentation

Add to transform for better generalization:

```python
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
])
```

### 2. Learning Rate Scheduling

Improve convergence:

```python
# Use cosine annealing
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=NUM_EPOCHS
)

# Or step decay
scheduler = optim.lr_scheduler.StepLR(
    optimizer, step_size=20, gamma=0.1
)
```

### 3. Early Stopping

Prevent overfitting:

```python
patience = 10
best_val_loss = float('inf')
patience_counter = 0

for epoch in range(NUM_EPOCHS):
    # ... training code ...
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
    else:
        patience_counter += 1
    
    if patience_counter >= patience:
        print("Early stopping!")
        break
```

### 4. Model Ensemble

Improve accuracy:

```python
# Train 3-5 models with different random seeds
# Average their predictions

predictions = []
for model_path in ['model1.pth', 'model2.pth', 'model3.pth']:
    model = load_model(model_path)
    pred = model(input)
    predictions.append(pred)

final_prediction = torch.mean(torch.stack(predictions), dim=0)
```

---

## 📈 Monitoring Training

### Using TensorBoard (Optional)

```bash
# Install tensorboard
pip install tensorboard

# Add to training script
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('runs/deforestation')

# In training loop
writer.add_scalar('Loss/train', train_loss, epoch)
writer.add_scalar('Loss/val', val_loss, epoch)
writer.add_scalar('IoU/train', train_iou, epoch)
writer.add_scalar('IoU/val', val_iou, epoch)

# View in browser
tensorboard --logdir=runs
```

### Manual Progress Tracking

```python
# Save metrics to CSV
import csv

with open('training_log.csv', 'w') as f:
    writer = csv.writer(f)
    writer.writerow(['Epoch', 'Train_Loss', 'Val_Loss', 'Train_IoU', 'Val_IoU'])
    
    for epoch in range(NUM_EPOCHS):
        # ... training ...
        writer.writerow([epoch, train_loss, val_loss, train_iou, val_iou])
```

---

## 🎓 Understanding the Code

### Model Architecture Flow

```
Input Image Pair (480×480×6)
        ↓
    Resize (256×256×6)
        ↓
    ┌─────────────┐
    │   Encoder   │  → Extract features
    │   (4 levels)│
    └──────┬──────┘
           │
    ┌──────┴──────┐
    │ Bottleneck  │  → Process features
    └──────┬──────┘
           │
    ┌──────┴──────┐
    │   Decoder   │  → Reconstruct mask
    │   (4 levels)│  → + Skip connections
    └──────┬──────┘
           │
    Output Mask (256×256×1)
```

### Training Loop Flow

```
For each epoch:
    ├─ For each batch:
    │   ├─ Load images (before, after)
    │   ├─ Load ground truth mask
    │   ├─ Forward pass → prediction
    │   ├─ Calculate loss
    │   ├─ Backward pass → gradients
    │   └─ Update weights
    │
    ├─ Validate on validation set
    ├─ Calculate metrics (IoU, F1, etc.)
    ├─ Update learning rate
    └─ Save best model
```

---

## 🌟 Advanced Usage

### Transfer Learning

Use pre-trained weights:

```python
# Load ImageNet pre-trained encoder
import torchvision.models as models

# Get ResNet encoder
resnet = models.resnet34(pretrained=True)

# Modify first conv to accept 6 channels
original_conv = resnet.conv1
resnet.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)

# Copy weights from first 3 channels, duplicate for next 3
with torch.no_grad():
    resnet.conv1.weight[:, :3] = original_conv.weight
    resnet.conv1.weight[:, 3:] = original_conv.weight
```

### Multi-GPU Training

```python
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs")
    model = nn.DataParallel(model)

model = model.to(device)
```

### Mixed Precision Training

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for inputs, targets in dataloader:
    optimizer.zero_grad()
    
    with autocast():
        outputs = model(inputs)
        loss = criterion(outputs, targets)
    
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

---

## 📞 Getting Help

### Check These First:

1. ✅ Python version ≥ 3.8
2. ✅ PyTorch installed correctly
3. ✅ Dataset in correct location
4. ✅ Sufficient disk space (> 2 GB)
5. ✅ Sufficient RAM (> 8 GB)

### Still Having Issues?

1. Run `python demo.py` to check setup
2. Check error messages carefully
3. Review this troubleshooting guide
4. Verify dataset integrity

---

## 🎯 Success Checklist

Before considering training complete:

- [ ] Training loss < 0.3
- [ ] Validation IoU > 0.70
- [ ] F1-Score > 0.75
- [ ] Visualizations look reasonable
- [ ] Model saved successfully
- [ ] Inference runs without errors

---

**Ready to detect deforestation! 🌳🛰️**
