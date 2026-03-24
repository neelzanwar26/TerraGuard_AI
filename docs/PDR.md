# Project Design Report (PDR)

## 1. Project Overview
**Project Name:** TerraGuard AI - Deforestation Detection  
**Objective:** To develop a production-ready machine learning system that automatically detects deforestation by comparing temporal satellite imagery, supporting UN SDG 13 (Climate Action) and SDG 15 (Life on Land).  
**Domain:** Deep Learning, Convolutional Neural Networks (CNNs), Computer Vision.  

---

## 2. Technical Stack
- **Programming Language:** Python 3.8+
- **Deep Learning Framework:** PyTorch (CUDA-accelerated)
- **Computer Vision:** OpenCV, Pillow, Torchvision
- **Data Manipulation:** NumPy, Pandas
- **Web Interface:** Streamlit
- **Version Control:** Git & GitHub

---

## 3. Architecture Design
The core of the system is a **Siamese U-Net Architecture**.
- **Input:** Two RGB satellite images (Before & After) from the same geographical tile.
- **Preprocessing:** Images are resized to 256x256, normalized using ImageNet statistics, and concatenated along the channel dimension to form a single 6-channel tensor.
- **Encoder (Contracting Path):** The network uses standard convolutions with ReLU activations and MaxPooling to capture the context and spatial relationships of the geographical area.
- **Decoder (Expanding Path):** Transposed convolutions combined with skip connections from the encoder reconstruct the spatial resolution.
- **Output:** A 1-channel binary mask (Values 0 or 1) representing the exact pixels where deforestation has occurred.

---

## 4. Implementation Pipeline

### Phase 1: Environment & Directory Setup
To ensure professional-grade software engineering standards, the project adopts a modular structure:
- `docs/`: Stores all markdown documentation, troubleshooting guides, and project reports.
- `data/`: Contains the satellite `images/` folder and `test.csv` / `train.csv`.
- `models/`: Safely hosts the heavy `.pth` compiled deep learning weights.
- `output/`: Captures all metrics, validation visualizations, and history graphs.
- `app.py` & core scripts remain at the root for immediate execution.

### Phase 2: AI Model Development (`model.py`)
- Programmed the `UNet` class to accept 6 channels.
- Formulated a custom **CombinedLoss** function summing **Binary Cross-Entropy (BCE)** and **Dice Loss**. BCE handles stable pixel-wise probability, while Dice Loss prevents class-imbalance failure (since deforestation masks are often mostly empty background).

### Phase 3: Data Pipeline & Training (`train_deforestation_model.py`)
- Created custom `DeforestationDataset` PyTorch loader to automatically fetch row-matched 'img_1' and 'img_2' from the CSV database.
- Implemented an Adam optimizer with `ReduceLROnPlateau` scheduling.
- Trained the model rapidly on NVIDIA GPU (CUDA), validating against Intersection over Union (IoU) and F1-score metrics. Saves the best state to `best_deforestation_model.pth`.

### Phase 4: Inference & Review (`inference_deforestation.py`)
- Developed a highly visual script to load the weights and feed unseen data (`test.csv`) into the model.
- Automatically generates comprehensive difference maps and side-by-side comparative grids, producing outputs like `prediction_comparison.png`.

### Phase 5: Web UI Dashboard Deployment (`app.py`)
- Engineered a graphical interface utilizing **Streamlit**.
- Implemented dual file-uploaders targeting the specific `dashboard_examples/` we separated for the examiner.
- The UI handles the complex raw-image to strictly-normalized Tensor conversions.
- Synthesizes the binary neural-output into an intuitive transparent red overlay masking directly onto the "After" image.

---

## 5. GitHub Deployment Strategy
1. **`.gitignore` enforcement:** Configured `.gitignore` to prevent the `models/*.pth` files (120MB+), `data/` images, `__pycache__`, and temporary environments from bloating the repository.
2. **Commit History:** Structured logical Git commits targeting only the source code (`.py`), Markdown files, and configurations (`requirements.txt`).
3. **Remote Push:** Created a seamless remote linkage to `https://github.com/neelzanwar26/[Repository-Name]` enabling recruiters and stakeholders to clone exclusively the skeleton code, rendering the repo lightweight and perfectly professional. 

---

## 6. Future Scope
- **Multi-Class Segmentation:** Upgrade the binary classifier into a multi-class system distinguishing between natural forest fires, industrial logging, and urban expansion.
- **AWS / Cloud Deployment:** Containerize the Streamlit dashboard using Docker and deploy via AWS EC2 or Google Cloud Run for public access without local CUDA requirements.
- **Video Temporal Tracking:** Allow the model to accept a chronological video or continuous sequence to track degradation speed over decades.
