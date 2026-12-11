# 🚗 Automated Number Plate Recognition (ANPR) System

An end-to-end Computer Vision and Image Processing application that detects vehicle license plates from traffic images, segments the plate region, and extracts the registration number using Optical Character Recognition (OCR) for automated toll and parking management.

## ✨ Key Features
- **Classical Image Processing Pipeline:** Grayscale conversion, Bilateral Filtering (edge-preserving noise removal), Canny Edge Detection, and Contour-based rectangular plate segmentation.
- **Robust OCR with Fallback:** Powered by EasyOCR with regex-based alphanumeric post-processing and full-image fallback.
- **Interactive Dashboard:** Built with Streamlit to visualize every intermediate image processing stage in real time.
- **Automated Entry Logging:** Tracks detected vehicles with timestamps and exports logs directly to CSV.

## 🛠️ Tech Stack
- **Language:** Python 3.9+
- **Computer Vision:** OpenCV, NumPy
- **OCR Engine:** EasyOCR
- **Web Interface:** Streamlit, Pillow, Pandas

## 📂 Project Architecture
```text
Input Image ─▶ Grayscale ─▶ Bilateral Filter ─▶ Canny Edges ─▶ Contour Detection ─▶ Plate Cropping ─▶ EasyOCR ─▶ Cleaned Plate Number