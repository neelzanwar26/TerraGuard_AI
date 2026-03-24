# 🏗️ Model Architecture Documentation

## Overview

This document provides a detailed explanation of the U-Net architecture used for deforestation detection.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Network Components](#network-components)
3. [Mathematical Details](#mathematical-details)
4. [Training Strategy](#training-strategy)
5. [Performance Metrics](#performance-metrics)

---

## Architecture Overview

### High-Level Design

```
┌─────────────────────────────────────────────────────────┐
│                    U-Net Architecture                    │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  Input: 6-channel image (2 RGB images concatenated)     │
│         Shape: [B, 6, 256, 256]                         │
│                                                          │
│  ┌────────────────────────────────────────────────┐    │
│  │           ENCODER (Downsampling)               │    │
│  │                                                │    │
│  │  Level 1:  [B,  6, 256, 256] → [B, 64, 256, 256] │
│  │  Level 2:  [B, 64, 128, 128] → [B,128, 128, 128] │
│  │  Level 3:  [B,128,  64,  64] → [B,256,  64,  64] │
│  │  Level 4:  [B,256,  32,  32] → [B,512,  32,  32] │
│  └───────────────────┬────────────────────────────┘    │
│                      │                                  │
│  ┌───────────────────┴────────────────────────────┐    │
│  │            BOTTLENECK                          │    │
│  │  [B, 512, 16, 16] → [B, 1024, 16, 16]         │    │
│  └───────────────────┬────────────────────────────┘    │
│                      │                                  │
│  ┌───────────────────┴────────────────────────────┐    │
│  │           DECODER (Upsampling)                 │    │
│  │                                                │    │
│  │  Level 4:  [B,1024, 16, 16] → [B,512,  32,  32] │
│  │  Level 3:  [B, 512, 32, 32] → [B,256,  64,  64] │
│  │  Level 2:  [B, 256, 64, 64] → [B,128, 128, 128] │
│  │  Level 1:  [B, 128,128,128] → [B, 64, 256, 256] │
│  └───────────────────┬────────────────────────────┘    │
│                      │                                  │
│  Output: Binary mask                                    │
│          Shape: [B, 1, 256, 256]                       │
│          Values: [0, 1] (probability of deforestation) │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

### Key Features

1. **Siamese Input Design**
   - Accepts two temporal images (before & after)
   - 6 channels total (3 per image)
   - Enables change detection

2. **Skip Connections**
   - Connect encoder to decoder
   - Preserve spatial information
   - Improve gradient flow

3. **Symmetric Architecture**
   - Encoder mirrors decoder
   - 4 levels of resolution
   - Gradual feature extraction

---

## Network Components

### 1. Double Convolution Block

The fundamental building block used throughout the network:

```python
DoubleConv:
    Conv2D(in_ch, out_ch, kernel=3, padding=1)
    ↓
    BatchNorm2D(out_ch)
    ↓
    ReLU
    ↓
    Conv2D(out_ch, out_ch, kernel=3, padding=1)
    ↓
    BatchNorm2D(out_ch)
    ↓
    ReLU
```

**Purpose:**
- Extract features at each level
- Normalize activations
- Non-linear transformations

**Parameters per block:**
```
First Conv:  in_ch × out_ch × 3 × 3 + out_ch
First BN:    out_ch × 2
Second Conv: out_ch × out_ch × 3 × 3 + out_ch
Second BN:   out_ch × 2
```

### 2. Encoder Path

```
Input [B, 6, 256, 256]
    ↓
┌───────────────────────┐
│ Level 1: DoubleConv   │ → [B, 64, 256, 256] → Skip1
│ (6 → 64 channels)     │
└─────────┬─────────────┘
          ↓ MaxPool2D(2)
    [B, 64, 128, 128]
    ↓
┌───────────────────────┐
│ Level 2: DoubleConv   │ → [B, 128, 128, 128] → Skip2
│ (64 → 128 channels)   │
└─────────┬─────────────┘
          ↓ MaxPool2D(2)
    [B, 128, 64, 64]
    ↓
┌───────────────────────┐
│ Level 3: DoubleConv   │ → [B, 256, 64, 64] → Skip3
│ (128 → 256 channels)  │
└─────────┬─────────────┘
          ↓ MaxPool2D(2)
    [B, 256, 32, 32]
    ↓
┌───────────────────────┐
│ Level 4: DoubleConv   │ → [B, 512, 32, 32] → Skip4
│ (256 → 512 channels)  │
└─────────┬─────────────┘
          ↓ MaxPool2D(2)
    [B, 512, 16, 16]
```

**Characteristics:**
- Spatial resolution decreases by 2× at each level
- Channel count increases by 2× at each level
- Feature abstraction increases with depth

### 3. Bottleneck

```
Input: [B, 512, 16, 16]
    ↓
┌───────────────────────┐
│   DoubleConv          │
│   (512 → 1024 ch)     │
└───────────────────────┘
    ↓
Output: [B, 1024, 16, 16]
```

**Purpose:**
- Highest level of abstraction
- Smallest spatial resolution
- Most semantic features

### 4. Decoder Path

```
Bottleneck [B, 1024, 16, 16]
    ↓
┌───────────────────────┐
│ Level 4:              │
│ UpConv (1024 → 512)   │ → [B, 512, 32, 32]
│ Concat with Skip4     │ → [B, 1024, 32, 32]
│ DoubleConv (1024→512) │ → [B, 512, 32, 32]
└─────────┬─────────────┘
          ↓
┌───────────────────────┐
│ Level 3:              │
│ UpConv (512 → 256)    │ → [B, 256, 64, 64]
│ Concat with Skip3     │ → [B, 512, 64, 64]
│ DoubleConv (512→256)  │ → [B, 256, 64, 64]
└─────────┬─────────────┘
          ↓
┌───────────────────────┐
│ Level 2:              │
│ UpConv (256 → 128)    │ → [B, 128, 128, 128]
│ Concat with Skip2     │ → [B, 256, 128, 128]
│ DoubleConv (256→128)  │ → [B, 128, 128, 128]
└─────────┬─────────────┘
          ↓
┌───────────────────────┐
│ Level 1:              │
│ UpConv (128 → 64)     │ → [B, 64, 256, 256]
│ Concat with Skip1     │ → [B, 128, 256, 256]
│ DoubleConv (128→64)   │ → [B, 64, 256, 256]
└─────────┬─────────────┘
          ↓
    [B, 64, 256, 256]
```

### 5. Output Layer

```
Input: [B, 64, 256, 256]
    ↓
Conv2D(64 → 1, kernel=1)
    ↓
Sigmoid activation
    ↓
Output: [B, 1, 256, 256]
Values in range [0, 1]
```

**Purpose:**
- Convert features to probability map
- Binary classification per pixel
- 1 = deforestation, 0 = no deforestation

---

## Mathematical Details

### Convolution Operation

For each convolutional layer:

```
Output_size = floor((Input_size + 2×Padding - Kernel_size) / Stride) + 1

For kernel=3, padding=1, stride=1:
Output_size = floor((Input_size + 2×1 - 3) / 1) + 1 = Input_size
```

### MaxPooling Operation

```
Output_size = floor((Input_size - Kernel_size) / Stride) + 1

For kernel=2, stride=2:
Output_size = floor((Input_size - 2) / 2) + 1 = Input_size / 2
```

### Transposed Convolution (UpConv)

```
Output_size = (Input_size - 1) × Stride + Kernel_size - 2×Padding

For kernel=2, stride=2, padding=0:
Output_size = (Input_size - 1) × 2 + 2 = Input_size × 2
```

### Skip Connection Concatenation

```
Encoder output:  [B, C1, H, W]
Decoder output:  [B, C2, H, W]
Concatenated:    [B, C1+C2, H, W]
```

### Parameter Count

Total trainable parameters: **31,037,633**

Breakdown:
```
Encoder:      ~15.8M parameters
Bottleneck:   ~9.4M parameters
Decoder:      ~5.8M parameters
Output:       ~65 parameters
```

---

## Training Strategy

### 1. Loss Function

**Combined Loss = 0.5 × BCE + 0.5 × Dice**

#### Binary Cross-Entropy (BCE)

```
BCE = -1/N × Σ [y × log(ŷ) + (1-y) × log(1-ŷ)]

where:
  N = total number of pixels
  y = ground truth (0 or 1)
  ŷ = predicted probability
```

**Characteristics:**
- Pixel-wise loss
- Good for well-separated classes
- Can be unstable with class imbalance

#### Dice Loss

```
Dice = 1 - (2 × |X ∩ Y| + ε) / (|X| + |Y| + ε)

where:
  X = predicted mask
  Y = ground truth mask
  ε = smoothing factor (1.0)
  |·| = sum of elements
  ∩ = element-wise multiplication
```

**Characteristics:**
- Measures overlap
- Robust to class imbalance
- Optimizes IoU directly

### 2. Optimization

**Optimizer: Adam**

```
Parameters:
  - Learning rate: 0.001
  - Beta1: 0.9
  - Beta2: 0.999
  - Epsilon: 1e-8
  - Weight decay: 0
```

**Learning Rate Schedule: ReduceLROnPlateau**

```
If validation loss doesn't improve for 5 epochs:
    learning_rate = learning_rate × 0.5
```

### 3. Data Processing

**Image Normalization:**

```
For each channel:
    normalized = (pixel - mean) / std

where:
    mean = [0.485, 0.456, 0.406]  # ImageNet statistics
    std = [0.229, 0.224, 0.225]
```

**Label Preprocessing:**

```
Original label values: [0, 255] or various grayscale
Converted to binary: 
    label = 1 if pixel > 127 else 0
```

---

## Performance Metrics

### 1. Intersection over Union (IoU)

```
IoU = |Predicted ∩ Truth| / |Predicted ∪ Truth|

Calculation:
    TP = True Positives (both predict and truth = 1)
    FP = False Positives (predict = 1, truth = 0)
    FN = False Negatives (predict = 0, truth = 1)
    
    IoU = TP / (TP + FP + FN)
```

**Interpretation:**
- 1.0 = Perfect prediction
- 0.8+ = Excellent
- 0.7-0.8 = Good
- 0.5-0.7 = Moderate
- <0.5 = Poor

### 2. Precision

```
Precision = TP / (TP + FP)
```

Measures: What proportion of predicted deforestation is actually deforestation?

### 3. Recall (Sensitivity)

```
Recall = TP / (TP + FN)
```

Measures: What proportion of actual deforestation did we detect?

### 4. F1-Score

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

Harmonic mean of precision and recall.

### 5. Accuracy

```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

Overall pixel-wise accuracy (can be misleading with class imbalance).

---

## Model Size and Complexity

### Memory Requirements

**Model weights:** ~120 MB (FP32)

**Training memory (batch_size=4, 256×256):**
```
Inputs:       4 × 6 × 256 × 256 × 4 bytes = 6.3 MB
Activations:  ~500 MB (intermediate feature maps)
Gradients:    ~240 MB (same as weights ×2)
Total:        ~750 MB
```

**Inference memory (single image):**
```
Model:        ~120 MB
Input:        6 × 256 × 256 × 4 bytes = 1.6 MB
Activations:  ~125 MB
Total:        ~250 MB
```

### Computational Complexity

**FLOPs per forward pass (256×256 input):**
```
Encoder:      ~15 GFLOPs
Bottleneck:   ~2 GFLOPs
Decoder:      ~8 GFLOPs
Total:        ~25 GFLOPs
```

**Inference speed (estimated):**
- GPU (RTX 3060): ~50 ms per image
- CPU (Intel i7): ~500 ms per image

---

## Design Decisions

### Why U-Net?

1. **Proven architecture** for medical image segmentation
2. **Skip connections** preserve spatial details
3. **Symmetric design** balances feature extraction and reconstruction
4. **Well-studied** with many variations and improvements

### Why 6-channel input?

1. **Siamese design** for temporal comparison
2. **Shared weights** for both images (implicitly through concatenation)
3. **Change detection** built into architecture
4. **Simpler** than separate encoders

### Why Combined Loss?

1. **BCE** optimizes pixel-wise accuracy
2. **Dice** optimizes spatial overlap (IoU)
3. **Combination** balances both objectives
4. **Robust** to class imbalance

### Why these hyperparameters?

1. **Batch size 4**: Balance between memory and convergence
2. **LR 0.001**: Standard Adam starting point
3. **Image size 256**: Balance between detail and speed
4. **50 epochs**: Enough for convergence on this dataset

---

## Future Improvements

### Architectural Enhancements

1. **Attention mechanisms** - Focus on important regions
2. **Residual connections** - Deeper networks
3. **Dilated convolutions** - Larger receptive fields
4. **Feature Pyramid Networks** - Multi-scale features

### Training Improvements

1. **Data augmentation** - Rotation, flipping, color jitter
2. **Mixed precision** - Faster training with FP16
3. **Multi-GPU** - Distributed training
4. **Curriculum learning** - Start with easy samples

### Model Variations

1. **Deeper U-Net** - More levels (5 or 6)
2. **Attention U-Net** - Add attention gates
3. **U-Net++** - Dense skip connections
4. **DeepLabV3+** - Alternative architecture

---

## References

1. **U-Net:** Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation" (2015)
2. **Dice Loss:** Milletari et al., "V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation" (2016)
3. **Change Detection:** Daudt et al., "Fully Convolutional Siamese Networks for Change Detection" (2018)

---

**End of Architecture Documentation**
