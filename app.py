import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

# Import the PyTorch U-Net Model Architecture
from model import UNet

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="TerraGuard AI",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded"
)

# App Title & Description
st.title("🌲 TerraGuard AI: Deforestation Detection")
st.markdown("""
Welcome to **TerraGuard AI**. This production-ready system utilizes an advanced **Siamese U-Net Deep Learning** model to automatically detect deforestation by comparing satellite imagery over time. 
This project proudly supports **UN SDG 13 (Climate Action)** and **SDG 15 (Life on Land)**.
""")

st.sidebar.header("Control Panel")
st.sidebar.markdown("""
**How to use:**
1. Upload the **Before** satellite image.
2. Upload the **After** satellite image.
3. Click "Run AI Analysis".
""")

# ==========================================
# AI MODEL LOADING & INITIALIZATION
# ==========================================
@st.cache_resource
def load_ai_model():
    model_path = 'best_deforestation_model.pth'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize architecture (6 channels in, 1 channel out)
    model = UNet(in_channels=6, out_channels=1).to(device)
    
    try:
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model, device, True
    except Exception as e:
        return None, device, False

model, device, is_model_loaded = load_ai_model()

if not is_model_loaded:
    st.error("Error: Could not load the AI model weights (`best_deforestation_model.pth`). Make sure you have trained the model or downloaded the pretrained weights into the project folder.")
    st.stop()

# ==========================================
# IMAGE PROCESSING FUNCTIONS
# ==========================================
def preprocess_image(image, image_size=256):
    """Resize, convert to Tensor, and Normalize for PyTorch"""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image)

def run_inference(img1_tensor, img2_tensor, model, device):
    """Concatenate images to 6-channel and predict"""
    # Create batch of 1
    img1_batch = img1_tensor.unsqueeze(0).to(device)
    img2_batch = img2_tensor.unsqueeze(0).to(device)
    
    # Combine to 6-channel tensor
    combined_input = torch.cat([img1_batch, img2_batch], dim=1)
    
    # Predict
    with torch.no_grad():
        prediction = model(combined_input)
        # Threshold at 0.5 probability
        binary_mask = (prediction > 0.5).float()
    
    return binary_mask.cpu().numpy().squeeze()

def create_overlay(after_image, predicted_mask):
    """Overlay the red deforest mask onto the after image"""
    # Resize mask to match original image if needed, here we resize image to 256
    after_cv = np.array(after_image.resize((256, 256)))
    if len(after_cv.shape) == 2:
        after_cv = cv2.cvtColor(after_cv, cv2.COLOR_GRAY2RGB)
    
    # Create a red mask layer
    red_layer = np.zeros_like(after_cv)
    red_layer[:, :, 0] = predicted_mask * 255  # Full Red for positive predictions
    
    # Blend images
    overlay = cv2.addWeighted(after_cv, 0.7, red_layer, 0.4, 0)
    return overlay

# ==========================================
# FILE UPLOAD WIDGETS
# ==========================================
col1, col2 = st.columns(2)

with col1:
    st.subheader("Time 1: Before Image")
    before_file = st.file_uploader("Upload pre-deforestation image (JPG/PNG)", type=['jpg', 'jpeg', 'png'], key='before')

with col2:
    st.subheader("Time 2: After Image")
    after_file = st.file_uploader("Upload post-deforestation image (JPG/PNG)", type=['jpg', 'jpeg', 'png'], key='after')

# ==========================================
# MAIN ANALYSIS EXECUTION
# ==========================================
if before_file and after_file:
    # Load raw PIL images
    img_before_raw = Image.open(before_file).convert('RGB')
    img_after_raw = Image.open(after_file).convert('RGB')
    
    # Display raw images uploaded
    st.markdown("---")
    st.subheader("Input Satellite Imagery")
    c1, c2 = st.columns(2)
    c1.image(img_before_raw, caption="Before (Time 1)", use_container_width=True)
    c2.image(img_after_raw, caption="After (Time 2)", use_container_width=True)
    
    st.markdown("---")
    
    # Action Button
    if st.button("🚀 Run AI Analysis", use_container_width=True, type="primary"):
        with st.spinner("Analyzing temporal changes via Siamese U-Net..."):
            # Preprocess
            tensor_before = preprocess_image(img_before_raw)
            tensor_after = preprocess_image(img_after_raw)
            
            # Predict
            mask_prediction = run_inference(tensor_before, tensor_after, model, device)
            
            # Generate Overlay
            overlay_result = create_overlay(img_after_raw, mask_prediction)
            
            # Results UI
            st.success("Analysis Complete!")
            
            # Show output
            st.subheader("Machine Learning Prediction Results")
            r1, r2 = st.columns(2)
            
            # Display binary map
            r1.image(mask_prediction, caption="Binary Probability Mask (White = Deforestation)", use_container_width=True, clamp=True)
            
            # Display intuitive overlay
            r2.image(overlay_result, caption="AI Detection Overlaid on 'After' Image (Red = Areas Cleared)", use_container_width=True)
            
            # Quantitative Metrics Mockup (Extrapolated for display)
            total_pixels = mask_prediction.size
            deforested_pixels = np.sum(mask_prediction)
            percentage = (deforested_pixels / total_pixels) * 100
            
            st.info(f"📊 **AI Assessment:** Approximately {percentage:.2f}% of the area in this tile exhibits new deforestation activities compared to Time 1.")

else:
    st.info("👆 Please upload both 'Before' and 'After' satellite images to begin the analysis.")

st.markdown("---")
st.markdown("<div style='text-align: center; color: grey;'>Developed for SDG 13 & 15. Powered by PyTorch & Streamlit.</div>", unsafe_allow_html=True)
