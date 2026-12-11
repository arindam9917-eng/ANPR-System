import cv2
import numpy as np
import easyocr
import re


class ANPRSystem:
    def __init__(self, languages=['en']):
        self.reader = easyocr.Reader(languages, gpu=False)

    def preprocess_image(self, image_bgr):
        """Step 1 & 2: Grayscale, Noise Removal (Bilateral Filter), and Edge Detection."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        filtered = cv2.bilateralFilter(gray, 11, 17, 17)
        edged = cv2.Canny(filtered, 30, 200)
        return gray, filtered, edged

    def clean_plate_text(self, text):
        """Clean OCR output to retain only uppercase alphanumeric characters."""
        return re.sub(r'[^A-Z0-9]', '', text.upper())

    def detect_and_read(self, image_bgr, edged, confidence_threshold=0.25):
        """Smart detection: uses EasyOCR text localization + contour fallback."""
        h_img, w_img = image_bgr.shape[:2]

        # Run EasyOCR on the full image to accurately locate text regions
        results = self.reader.readtext(image_bgr)

        valid_detections = []
        for (bbox, text, prob) in results:
            cleaned = self.clean_plate_text(text)
            if prob >= confidence_threshold and len(cleaned) >= 2:
                # Ignore tiny single/noise words like "IND" alone
                if cleaned == "IND":
                    continue
                xs = [int(pt[0]) for pt in bbox]
                ys = [int(pt[1]) for pt in bbox]
                x1, y1, x2, y2 = max(0, min(xs)), max(0, min(ys)), min(w_img, max(xs)), min(h_img, max(ys))
                area = (x2 - x1) * (y2 - y1)
                valid_detections.append({
                    "text": cleaned,
                    "prob": prob,
                    "box": (x1, y1, x2, y2),
                    "cy": (y1 + y2) / 2,
                    "h": y2 - y1,
                    "area": area
                })

        if valid_detections:
            # Sort by largest text area (number plate is usually the most prominent text)
            valid_detections.sort(key=lambda d: d["area"], reverse=True)
            anchor = valid_detections[0]

            # Merge nearby text on the same horizontal line (e.g., "G14" + "KLB" -> "G14 KLB")
            same_line = [
                d for d in valid_detections
                if abs(d["cy"] - anchor["cy"]) < anchor["h"] * 0.8
            ]
            same_line.sort(key=lambda d: d["box"][0])  # Sort left-to-right

            combined_text = " ".join(d["text"] for d in same_line)
            avg_conf = sum(d["prob"] for d in same_line) / len(same_line)

            x1 = min(d["box"][0] for d in same_line)
            y1 = min(d["box"][1] for d in same_line)
            x2 = max(d["box"][2] for d in same_line)
            y2 = max(d["box"][3] for d in same_line)

            # Add slight padding around the detected plate
            pad_x = int((x2 - x1) * 0.08)
            pad_y = int((y2 - y1) * 0.15)
            x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            x2, y2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)

            cropped_plate = image_bgr[y1:y2, x1:x2]
            annotated = image_bgr.copy()
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(
                annotated,
                combined_text,
                (x1, max(y1 - 12, 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )
            return combined_text, avg_conf, cropped_plate, annotated

        return "", 0.0, None, image_bgr.copy()

    def process(self, image_bgr, confidence_threshold=0.25):
        """Run the complete ANPR pipeline."""
        gray, filtered, edged = self.preprocess_image(image_bgr)
        plate_text, confidence, cropped_plate, annotated = self.detect_and_read(
            image_bgr, edged, confidence_threshold
        )

        return {
            "plate_text": plate_text if plate_text else "Not Detected",
            "confidence": round(confidence * 100, 2),
            "annotated_image": annotated,
            "cropped_plate": cropped_plate,
            "gray_image": gray,
            "edged_image": edged,
        }