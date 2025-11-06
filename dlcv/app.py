import streamlit as st
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt

# ========== Configuration ==========
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 4  # 0=bg, 1=Johnson grass, 2=Purslane, 3=Field bindweed

CLASS_LABELS = {
    1: "Johnson grass",
    2: "Purslane",
    3: "Field bindweed"
}

CLASS_COLORS = {
    1: [255, 0, 0],     # Red
    2: [0, 0, 255],     # Blue
    3: [255, 255, 0]    # Yellow
}

# ========== Load Model ==========
@st.cache_resource
def load_model():
    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
    model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

# ========== Transform ==========
def get_transform():
    return A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

# ========== Prediction ==========
def predict(image: Image.Image, model):
    original = np.array(image.convert("RGB"))
    transform = get_transform()
    augmented = transform(image=original)
    img_tensor = augmented['image'].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(img_tensor)['out']
        pred = torch.argmax(output.squeeze(), dim=0).cpu().numpy()

    # 🔑 Resize mask back to original image size
    pred_resized = np.array(
        Image.fromarray(pred.astype(np.uint8)).resize(
            (original.shape[1], original.shape[0]), resample=Image.NEAREST
        )
    )

    return original, pred_resized

# ========== Visualization ==========
def overlay_mask(image, mask):
    overlay = np.zeros_like(image)
    for class_id, color in CLASS_COLORS.items():
        overlay[mask == class_id] = color
    blended = (0.6 * image + 0.4 * overlay).astype(np.uint8)
    return blended

# ========== Area Calculation ==========
def calculate_area(mask):
    total_area = mask.size
    class_areas = {CLASS_LABELS[c]: np.sum(mask == c) for c in CLASS_LABELS}
    class_percentages = {k: f"{(v / total_area) * 100:.2f}%" for k, v in class_areas.items()}
    return class_areas, class_percentages

# ========== Streamlit UI ==========
st.set_page_config(page_title="Weed Detection", layout="centered")

st.title("🌱 Weed Detection in Crop Field Images")
st.markdown("Upload a crop field image. The model will segment weed areas and identify weed types:")

with st.expander("Legend", expanded=False):
    for c, name in CLASS_LABELS.items():
        color = CLASS_COLORS[c]
        st.markdown(f"- **{name}** — `RGB: {color}`")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Predicting..."):
        model = load_model()
        original, mask = predict(image, model)
        overlay = overlay_mask(original, mask)
        areas, percents = calculate_area(mask)

    st.subheader("🔍 Prediction Overlay")
    st.image(overlay, caption="Segmentation Overlay", use_column_width=True)

    st.subheader("📊 Weed Area Breakdown")
    st.write("Area (in pixels):")
    st.json(areas)

    st.write("Area (percentage):")
    st.json(percents)
