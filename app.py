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
    "Upload any vehicle **Image** or **PDF document** to detect, segment, and extract the registration number for automated toll & parking management."
)

# All image formats + PDF supported
uploaded_file = st.file_uploader(
    "Upload Vehicle Image or PDF (JPG, PNG, WEBP, BMP, TIFF, PDF)",
    type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "pdf"]
)

def load_images_from_upload(file):
    """Convert uploaded Image or PDF pages into a list of PIL RGB images."""
    images = []
    file_ext = file.name.split(".")[-1].lower()

    if file_ext == "pdf":
        pdf_bytes = file.read()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)
    else:
        img = Image.open(file).convert("RGB")
        images.append(img)

    return images

if uploaded_file is not None:
    try:
        images = load_images_from_upload(uploaded_file)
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
            log_name = f"{uploaded_file.name} (Page {idx})" if len(images) > 1 else uploaded_file.name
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
            st.image(pil_image, use_container_width=True)
        with col2:
            st.subheader("Detected Plate Region")
            annotated_rgb = cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, use_container_width=True)

        # Step-by-Step Image Processing Pipeline
        if show_pipeline:
            st.markdown("---")
            st.subheader("🛠️ Image Processing Pipeline Steps")
            p1, p2, p3 = st.columns(3)
            with p1:
                st.caption("1. Grayscale Conversion")
                st.image(result["gray_image"], use_container_width=True)
            with p2:
                st.caption("2. Canny Edge Detection")
                st.image(result["edged_image"], use_container_width=True)
            with p3:
                st.caption("3. Segmented Number Plate")
                if result["cropped_plate"] is not None:
                    crop_rgb = cv2.cvtColor(result["cropped_plate"], cv2.COLOR_BGR2RGB)
                    st.image(crop_rgb, use_container_width=True)
                else:
                    st.warning("Contour segmentation bypassed (Fallback OCR used).")

        st.markdown("---")

# Toll / Parking Log Section
if st.session_state.logs:
    st.subheader("📋 Automated Entry Log (Toll / Parking)")
    df = pd.DataFrame(st.session_state.logs)
    st.dataframe(df, use_container_width=True)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Entry Log (CSV)",
        data=csv,
        file_name="anpr_vehicle_log.csv",
        mime="text/csv"
    )