import os
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import fitz  # PyMuPDF for PDF support
from datetime import datetime
from PIL import Image
from anpr import ANPRSystem

st.set_page_config(
    page_title="ANPR System | Automated Number Plate Recognition",
    page_icon="🚗",
    layout="wide"
)

@st.cache_resource
def load_anpr_model():
    return ANPRSystem()

anpr = load_anpr_model()

if "logs" not in st.session_state:
    st.session_state.logs = []

# Sidebar
st.sidebar.title("⚙️ System Settings")
confidence_threshold = st.sidebar.slider(
    "OCR Confidence Threshold", 0.1, 0.9, 0.25, 0.05
)
show_pipeline = st.sidebar.checkbox("Show Image Processing Pipeline", value=True)
st.sidebar.markdown("---")
st.sidebar.info(
    "**Tech Stack:**\n- Python\n- OpenCV (Image Processing)\n- EasyOCR (Text Extraction)\n- PyMuPDF (PDF Processing)\n- Streamlit (Web UI)"
)

# Main Header
st.title("🚗 Automated Number Plate Recognition (ANPR) System")
st.markdown(
    "Drag & drop any vehicle **Image / PDF**, or pick a built-in **Sample File** for instant demo."
)

# Input Options: Drag & Drop + Built-in Sample Selector
SUPPORTED_EXTS = ("jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "pdf")
SAMPLE_DIR = "sample_images"

tab1, tab2 = st.tabs(["📤 Drag & Drop / Upload", "📂 Use Sample Images (Demo)"])

selected_bytes = None
selected_name = None

with tab1:
    uploaded_file = st.file_uploader(
        "Drag and drop a Vehicle Image or PDF here",
        type=list(SUPPORTED_EXTS)
    )
    if uploaded_file is not None:
        selected_bytes = uploaded_file.read()
        selected_name = uploaded_file.name

with tab2:
    sample_files = []
    if os.path.exists(SAMPLE_DIR):
        sample_files = sorted([
            f for f in os.listdir(SAMPLE_DIR)
            if f.lower().endswith(SUPPORTED_EXTS)
        ])

    if sample_files:
        chosen_sample = st.selectbox(
            "Select a sample vehicle image or PDF:",
            ["-- Select a file --"] + sample_files
        )
        if chosen_sample != "-- Select a file --" and selected_bytes is None:
            sample_path = os.path.join(SAMPLE_DIR, chosen_sample)
            with open(sample_path, "rb") as f:
                selected_bytes = f.read()
            selected_name = chosen_sample
    else:
        st.info("Add sample images/PDFs inside the `sample_images/` folder to see them here.")


def load_images_from_bytes(file_bytes, file_name):
    """Convert uploaded/sample Image or PDF bytes into a list of PIL RGB images."""
    import io
    images = []
    file_ext = file_name.split(".")[-1].lower()

    if file_ext == "pdf":
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        images.append(img)

    return images


if selected_bytes is not None and selected_name is not None:
    try:
        images = load_images_from_bytes(selected_bytes, selected_name)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        st.stop()

    for idx, pil_image in enumerate(images, start=1):
        if len(images) > 1:
            st.markdown(f"## 📄 Page {idx}")

        image_np = np.array(pil_image)
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

        with st.spinner(f"Processing {'page ' + str(idx) if len(images) > 1 else 'image'} and running OCR..."):
            result = anpr.process(image_bgr, confidence_threshold)

        # Top Result Metrics
        st.markdown("### 🔍 Detection Result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Detected Plate Number", result["plate_text"])
        m2.metric("OCR Confidence", f"{result['confidence']}%")
        m3.metric("Status", "Verified ✅" if result["plate_text"] != "Not Detected" else "Retry ⚠️")

        # Add to Toll/Parking Log
        if result["plate_text"] != "Not Detected":
            log_name = f"{selected_name} (Page {idx})" if len(images) > 1 else selected_name
            entry = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "File Name": log_name,
                "Plate Number": result["plate_text"],
                "Confidence (%)": result["confidence"]
            }
            if not st.session_state.logs or st.session_state.logs[-1]["File Name"] != log_name:
                st.session_state.logs.append(entry)

        # Original vs Annotated Image
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Input")
            st.image(pil_image, width="stretch")
        with col2:
            st.subheader("Detected Plate Region")
            annotated_rgb = cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, width="stretch")

        # Step-by-Step Image Processing Pipeline
        if show_pipeline:
            st.markdown("---")
            st.subheader("🛠️ Image Processing Pipeline Steps")
            p1, p2, p3 = st.columns(3)
            with p1:
                st.caption("1. Grayscale Conversion")
                st.image(result["gray_image"], width="stretch")
            with p2:
                st.caption("2. Canny Edge Detection")
                st.image(result["edged_image"], width="stretch")
            with p3:
                st.caption("3. Segmented Number Plate")
                if result["cropped_plate"] is not None:
                    crop_rgb = cv2.cvtColor(result["cropped_plate"], cv2.COLOR_BGR2RGB)
                    st.image(crop_rgb, width="stretch")
                else:
                    st.warning("Contour segmentation bypassed (Fallback OCR used).")

        st.markdown("---")

# Toll / Parking Log Section
if st.session_state.logs:
    st.subheader("📋 Automated Entry Log (Toll / Parking)")
    df = pd.DataFrame(st.session_state.logs)
    st.dataframe(df, width="stretch")
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Entry Log (CSV)",
        data=csv,
        file_name="anpr_vehicle_log.csv",
        mime="text/csv"
    )