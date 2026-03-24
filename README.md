# 🌲 TerraGuard AI (Deforestation Detection System)
![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20Accelerated-EE4C2C.svg)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)
![SDG](https://img.shields.io/badge/UN%20SDGs-13%20%26%2015-green.svg)

**TerraGuard AI** is a production-ready, deep-learning powered software designed to automatically detect and map deforestation activities by comparing temporal satellite imagery. 

Developed natively to support **UN SDG 13 (Climate Action)** and **SDG 15 (Life on Land)**, this project bridges robust Computer Vision capabilities with an interactive, end-to-end user web interface.

## 🚀 Final Output & Demonstration
Once a "Before" and "After" satellite image is uploaded, the Siamese U-Net natively calculates the temporal shift and generates a precise binary mask highlighting entirely deforested areas:

![Deforestation Final Output](assets/prediction_comparison.png)

## 🏗️ Technical Architecture
This system utilizes a **Siamese U-Net** structure.
Instead of classifying simple static images, the network is uniquely configured to accept a concatenated 6-channel tensor (2 images × 3 RGB channels) at the input layer. The contracting path captures geographical context while the expansive path accurately predicts exact pixel boundaries of environmental decay.

The loss function is a dynamic combination of **Binary Cross-Entropy (BCE)** and **Dice Loss** to stabilize gradients against highly imbalanced satellite tiles.

## 📂 Project Structure
The repository is engineered under standard clean software architecture protocols:
```
├── app.py                         # Streamlit Web Dashboard File
├── train_deforestation_model.py   # Training script (supports GPU acceleration)
├── inference_deforestation.py     # Inference execution script
├── model.py                       # Siamese U-Net PyTorch architecture
├── requirements.txt               # All Python Dependencies
├── dashboard_examples/            # 5 Clean Pre/Post image pairs for UI testing
├── docs/                          # Project Design Reports (PDR) and guides
└── assets/                        # Readme visual assets
```
*(Note: To comply with Git space limits, the `data/` datasets, `output/` visualizations, and `models/` 300MB weights files are ignored by `.gitignore` and generated locally).*

## 💻 Installation & Usage
### 1. Environment Setup
Clone this repository and install the framework libraries natively into your Python 3.8+ environment.
```bash
git clone https://github.com/neelzanwar26/TerraGuard_AI.git
cd TerraGuard_AI
pip install -r requirements.txt
```

### 2. Launching the Web Dashboard
You can instantly visualize the analytical abilities of the AI using the built-in interface.
```bash
streamlit run app.py
```
*(We have provided 5 `dashboard_examples` in the repository so you can test the UI without downloading the massive core datasets).*

### 3. Training the AI
If you download the dataset into a local `data/` branch, you can orchestrate the training logic targeting your own NVIDIA Graphics Card.
```bash
python train_deforestation_model.py
```

## 🌐 Notes on GitHub Pages Deployment
GitHub Pages strictly hosts HTML/CSS/JS (static sites). Because this Dashboard requires a live Python backend and active PyTorch compute graphs, it cannot be published via GitHub pages natively. 

If public hosting is required, deploy effortlessly using **Streamlit Community Cloud** or wrap the environment within a Docker Container for AWS/GCP routing.

---
*Built with ❤️ for a Greener Planet.*
