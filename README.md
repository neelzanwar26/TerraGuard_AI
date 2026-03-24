# 🌳 Deforestation Detection AI/ML Model

**An AI-powered solution for detecting deforestation using satellite imagery**  
Supporting **SDG 13 (Climate Action)** and **SDG 15 (Life on Land)**

---

## 📋 Project Overview

This project implements a deep learning model using **U-Net architecture** to automatically detect deforestation from temporal satellite images. The model compares "before" and "after" satellite imagery to identify areas where forests have been cleared or degraded.

### Key Features

✅ **State-of-the-art U-Net architecture** with skip connections  
✅ **Siamese input design** for temporal change detection  
✅ **Combined loss function** (BCE + Dice Loss) for better segmentation  
✅ **Comprehensive evaluation metrics** (IoU, Precision, Recall, F1-Score)  
✅ **Visualization tools** for prediction analysis  
✅ **Production-ready code** with proper error handling  

---

## 🏗️ Architecture

### Model: U-Net for Semantic Segmentation

```
Input: 6-channel tensor (2 × RGB images)
        ↓
    [Encoder Path]
    - Conv + BN + ReLU (×2)
    - MaxPool
    - Repeat 4 times
        ↓
    [Bottleneck]
    - Conv + BN + ReLU (×2)
        ↓
    [Decoder Path]
    - UpConv
    - Skip connection
    - Conv + BN + ReLU (×2)
    - Repeat 4 times
        ↓
    Output: Binary segmentation mask
```

**Total Parameters:** ~31 million  
**Input Size:** 256×256×6 (two RGB images concatenated)  
**Output Size:** 256×256×1 (binary mask)

---

## 📊 Dataset

### Structure
- **Training samples:** 301
- **Test samples:** 33
- **Image size:** 480×480 (resized to 256×256)
- **Format:** RGB satellite images (JPG) + Binary masks (PNG)

### Data Organization
```
images/
├── 10001_0/
│   ├── 0.jpg, 1.jpg, ...           # Satellite images
│   └── project-*/
│       └── task-*-deforest-0.png   # Ground truth masks
├── 10001_2/
└── ...
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd deforestation-detection

# Install dependencies
pip install -r requirements.txt
```

### 2. Verify Dataset

Make sure your directory structure looks like this:
```
deforestation-detection/
├── train.csv
├── test.csv
├── images/
│   ├── 10001_0/
│   ├── 10001_2/
│   └── ...
├── train_deforestation_model.py
├── inference_deforestation.py
└── requirements.txt
```

### 3. Train the Model

```bash
python train_deforestation_model.py
```

**Training Configuration:**
- Batch size: 4
- Learning rate: 0.001
- Epochs: 50
- Optimizer: Adam
- LR Scheduler: ReduceLROnPlateau

**Expected Output:**
- `best_deforestation_model.pth` - Best model checkpoint
- `final_deforestation_model.pth` - Final model checkpoint
- `training_history.png` - Training curves

### 4. Run Inference

```bash
python inference_deforestation.py
```

**Output:**
- `prediction_sample_*.png` - Individual prediction visualizations
- `prediction_comparison.png` - Grid comparison of multiple predictions
- `inference_results.pth` - Detailed evaluation metrics

### 5. Interactive Web Dashboard (UI)

For an interactive, production-ready experience, launch the Streamlit graphical interface:

```bash
streamlit run app.py
```

This will open a local web server (typically at `http://localhost:8501`) where you can visually upload "Before" and "After" satellite images, run the AI, and see the interactive detection overlay directly in your browser!

---

## 📈 Model Performance

### Metrics

The model is evaluated using:

| Metric | Description | Target |
|--------|-------------|--------|
| **IoU** | Intersection over Union | > 0.75 |
| **Precision** | True Positives / (TP + FP) | > 0.80 |
| **Recall** | True Positives / (TP + FN) | > 0.80 |
| **F1-Score** | Harmonic mean of Precision & Recall | > 0.80 |
| **Accuracy** | Overall pixel accuracy | > 0.85 |

### Loss Function

**Combined Loss = 0.5 × BCE Loss + 0.5 × Dice Loss**

- **BCE Loss:** Binary Cross-Entropy for pixel-wise classification
- **Dice Loss:** Optimizes for overlap between prediction and ground truth

---

## 💻 Usage Examples

### Training with Custom Parameters

```python
# Modify hyperparameters in train_deforestation_model.py
BATCH_SIZE = 8          # Increase if you have more GPU memory
LEARNING_RATE = 0.0005  # Lower learning rate for fine-tuning
NUM_EPOCHS = 100        # Train longer for better results
IMAGE_SIZE = 512        # Larger images (requires more memory)
```

### Loading and Using Trained Model

```python
import torch
from train_deforestation_model import UNet

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UNet(in_channels=6, out_channels=1).to(device)

checkpoint = torch.load('best_deforestation_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Make prediction
with torch.no_grad():
    prediction = model(input_tensor)
    prediction = torch.sigmoid(prediction)
```

### Predicting on New Images

```python
from PIL import Image
import torchvision.transforms as transforms

# Load and preprocess images
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
])

img1 = transform(Image.open('before.jpg')).unsqueeze(0)
img2 = transform(Image.open('after.jpg')).unsqueeze(0)

# Concatenate images
input_tensor = torch.cat([img1, img2], dim=1).to(device)

# Predict
with torch.no_grad():
    mask = model(input_tensor)
    mask = (mask > 0.5).float()  # Binary threshold
```

---

## 📁 File Descriptions

### Core Files

| File | Description |
|------|-------------|
| `train_deforestation_model.py` | Main training script with U-Net implementation |
| `inference_deforestation.py` | Inference and visualization script |
| `requirements.txt` | Python dependencies |
| `README.md` | This documentation |

### Generated Files (After Training)

| File | Description |
|------|-------------|
| `best_deforestation_model.pth` | Best model checkpoint (highest validation IoU) |
| `final_deforestation_model.pth` | Final model after all epochs |
| `training_history.png` | Loss and IoU curves |
| `prediction_sample_*.png` | Individual prediction visualizations |
| `prediction_comparison.png` | Grid of predictions vs ground truth |
| `inference_results.pth` | Detailed evaluation metrics |

---

## 🎨 Visualization Outputs

### Training History Plot
Shows training and validation loss/IoU curves over epochs

### Individual Predictions
5-panel visualization:
1. **Before Image** - Satellite image at time T1
2. **After Image** - Satellite image at time T2
3. **Ground Truth** - Manually annotated deforestation mask
4. **Prediction** - Model-predicted deforestation mask
5. **Overlay** - Prediction overlaid on after image

### Comparison Grid
Multi-sample grid showing:
- Input image (after)
- Ground truth mask
- Predicted mask with IoU score
- Error map (absolute difference)

---

## 🔧 Customization

### Adjusting Model Capacity

```python
# In train_deforestation_model.py, modify DoubleConv channels
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            # Smaller model: use fewer channels
            # Larger model: increase channel multiplier
        )
```

### Data Augmentation

```python
# Add to dataset transform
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

---

## 🌍 Real-World Applications

### Environmental Monitoring
- Track illegal logging activities
- Monitor protected forest areas
- Assess forest degradation rates
- Generate automated alerts for rapid response

### Policy & Compliance
- Verify compliance with forest conservation laws
- Support carbon credit verification
- Monitor REDD+ (Reducing Emissions from Deforestation and forest Degradation) projects

### Research & Analysis
- Study deforestation patterns over time
- Correlate deforestation with climate data
- Assess biodiversity habitat loss
- Support land use planning

---

## 🎯 Future Enhancements

### Model Improvements
- [ ] Multi-class segmentation (forest types, degradation levels)
- [ ] Attention mechanisms for better feature extraction
- [ ] Temporal modeling with LSTM/Transformers
- [ ] Ensemble methods for improved accuracy

### Dataset Expansion
- [ ] Multi-temporal sequences (>2 time points)
- [ ] Multi-spectral satellite data (Landsat, Sentinel)
- [ ] Higher resolution imagery
- [ ] Global coverage dataset

### Deployment
- [ ] Web application interface
- [ ] Real-time monitoring system
- [ ] Mobile app for field verification
- [ ] API for integration with GIS systems

---

## 📚 Technical References

### Deep Learning Architecture
- **U-Net:** [Original Paper](https://arxiv.org/abs/1505.04597)
- **Change Detection:** Siamese networks for temporal analysis
- **Loss Functions:** Combined BCE + Dice for segmentation

### Remote Sensing
- **Satellite Imagery:** Optical RGB satellite data
- **Change Detection:** Bi-temporal image comparison
- **Segmentation:** Pixel-wise classification

---

## 🤝 Contributing to SDGs

### SDG 13: Climate Action
- **Target 13.2:** Integrate climate change measures into policies
- **Impact:** Monitor carbon sinks and forest carbon stocks
- **Application:** Support climate change mitigation strategies

### SDG 15: Life on Land
- **Target 15.2:** Promote sustainable forest management
- **Target 15.b:** Mobilize resources for sustainable forestry
- **Impact:** Combat illegal logging and forest degradation
- **Application:** Protect biodiversity and ecosystem services

---

## ⚠️ System Requirements

### Minimum Requirements
- **RAM:** 8 GB
- **GPU:** NVIDIA GPU with 4 GB VRAM (recommended)
- **Storage:** 2 GB free space
- **OS:** Windows 10/11, Linux, macOS

### Recommended Requirements
- **RAM:** 16 GB
- **GPU:** NVIDIA GPU with 8+ GB VRAM (RTX 3060 or better)
- **Storage:** 10 GB free space
- **CUDA:** Version 11.7 or later

### CPU-Only Mode
The model can run on CPU but will be significantly slower:
- Training: ~10-20x slower
- Inference: ~5-10x slower

---

## 🐛 Troubleshooting

### CUDA Out of Memory
```python
# Reduce batch size
BATCH_SIZE = 2

# Reduce image size
IMAGE_SIZE = 128
```

### Poor Performance
```python
# Train longer
NUM_EPOCHS = 100

# Use learning rate scheduling
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

# Add data augmentation
# (See Customization section)
```

### File Not Found Errors
```bash
# Verify dataset structure
python -c "import os; print(os.path.exists('train.csv'))"
python -c "import os; print(os.path.exists('images'))"
```

---

## 📞 Support & Contact

For issues, questions, or contributions:
- Check existing error messages in terminal output
- Verify all dependencies are installed correctly
- Ensure dataset is properly structured
- Review training logs for convergence issues

---

## 📜 License & Acknowledgments

### Dataset
- Deforestation annotation dataset (Lalit.zip)
- Manually labeled satellite imagery for change detection

### Model
- Based on U-Net architecture for semantic segmentation
- Implemented with PyTorch deep learning framework

### SDG Alignment
- Supports UN Sustainable Development Goals 13 & 15
- Contributes to global environmental monitoring efforts

---

## 🎓 Citation

If you use this code in your research, please cite:

```
Deforestation Detection using U-Net Architecture
AI/ML Model for SDG 13 (Climate Action) and SDG 15 (Life on Land)
2024
```

---

## ✨ Quick Command Reference

```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python train_deforestation_model.py

# Run inference
python inference_deforestation.py

# Monitor training (if using tensorboard)
tensorboard --logdir=runs

# Check CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

**Made with 💚 for our planet's forests**  
*Protecting forests, one pixel at a time* 🌲
