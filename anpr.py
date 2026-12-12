import cv2
import numpy as np
import easyocr
import re


class ANPRSystem:
    STATE_CODES = (
        "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",
        "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD",
        "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "PB", "PY", "RJ",
        "SK", "TN", "TR", "TS", "UK", "UP", "WB"
    )

    TO_DIGIT = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'Z': '2', 'S': '5', 'G': '6', 'B': '8'}
    TO_LETTER = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '6': 'G', '8': 'B'}

    def __init__(self, languages=['en']):
        self.reader = easyocr.Reader(languages, gpu=False)

    def preprocess_image(self, image_bgr):
        """Step 1 & 2: Grayscale, Noise Removal (Bilateral Filter), and Edge Detection."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        filtered = cv2.bilateralFilter(gray, 11, 17, 17)
        edged = cv2.Canny(filtered, 30, 200)
        return gray, filtered, edged

    def enhance_cropped_plate(self, cropped_bgr):
        """Upscale 2x and apply CLAHE contrast enhancement for sharper OCR."""
        upscaled = cv2.resize(cropped_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return enhanced

    def format_indian_plate(self, raw_text):
        """Strip IND/leading noise and auto-fix common OCR confusions using Indian RTO format."""
        cleaned = re.sub(r'[^A-Z0-9]', '', raw_text.upper())
        if len(cleaned) < 6:
            return cleaned

        # Strip leading noise before a valid Indian state code (e.g., "EKL27..." or "INDKL27...")
        for i in range(min(4, len(cleaned) - 5)):
            if cleaned[i:i+2] in self.STATE_CODES:
                cleaned = cleaned[i:]
                break

        # Apply positional fixes for standard 9 or 10-char Indian plates:
        # [2 Letters: State] [2 Digits: RTO] [1-2 Letters: Series] [4 Digits: Number]
        chars = list(cleaned)
        if len(chars) in (9, 10):
            # First 2 chars -> always letters
            for idx in (0, 1):
                chars[idx] = self.TO_LETTER.get(chars[idx], chars[idx])
            # Next 2 chars -> always digits
            for idx in (2, 3):
                chars[idx] = self.TO_DIGIT.get(chars[idx], chars[idx])
            # Last 4 chars -> always digits
            for idx in range(len(chars) - 4, len(chars)):
                chars[idx] = self.TO_DIGIT.get(chars[idx], chars[idx])

        return "".join(chars)

    def detect_and_read(self, image_bgr, confidence_threshold=0.25):
        """Locate plate via EasyOCR, enhance cropped region, and re-read for higher accuracy."""
        h_img, w_img = image_bgr.shape[:2]
        results = self.reader.readtext(image_bgr)

        valid_detections = []
        for (bbox, text, prob) in results:
            cleaned = re.sub(r'[^A-Z0-9]', '', text.upper())
            if prob >= confidence_threshold and len(cleaned) >= 2 and cleaned != "IND":
                xs = [int(pt[0]) for pt in bbox]
                ys = [int(pt[1]) for pt in bbox]
                x1, y1 = max(0, min(xs)), max(0, min(ys))
                x2, y2 = min(w_img, max(xs)), min(h_img, max(ys))
                valid_detections.append({
                    "text": cleaned,
                    "prob": prob,
                    "box": (x1, y1, x2, y2),
                    "cy": (y1 + y2) / 2,
                    "h": y2 - y1,
                    "area": (x2 - x1) * (y2 - y1)
                })

        if not valid_detections:
            return "", 0.0, None, image_bgr.copy()

        # Pick largest text region and merge same-line fragments
        valid_detections.sort(key=lambda d: d["area"], reverse=True)
        anchor = valid_detections[0]
        same_line = [
            d for d in valid_detections
            if abs(d["cy"] - anchor["cy"]) < anchor["h"] * 0.8
        ]
        same_line.sort(key=lambda d: d["box"][0])

        initial_text = "".join(d["text"] for d in same_line)
        initial_conf = sum(d["prob"] for d in same_line) / len(same_line)

        x1 = min(d["box"][0] for d in same_line)
        y1 = min(d["box"][1] for d in same_line)
        x2 = max(d["box"][2] for d in same_line)
        y2 = max(d["box"][3] for d in same_line)

        pad_x = int((x2 - x1) * 0.08)
        pad_y = int((y2 - y1) * 0.15)
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)

        cropped_plate = image_bgr[y1:y2, x1:x2]

        # Second pass: Zoom + CLAHE contrast enhancement on the cropped plate
        best_text, best_conf = initial_text, initial_conf
        if cropped_plate.size > 0:
            enhanced = self.enhance_cropped_plate(cropped_plate)
            refined_results = self.reader.readtext(enhanced)
            refined_parts = [
                (re.sub(r'[^A-Z0-9]', '', t.upper()), p)
                for (_, t, p) in refined_results
                if p >= confidence_threshold and re.sub(r'[^A-Z0-9]', '', t.upper()) not in ("", "IND")
            ]
            if refined_parts:
                ref_text = "".join(t for t, _ in refined_parts)
                ref_conf = sum(p for _, p in refined_parts) / len(refined_parts)
                if ref_conf > best_conf and len(ref_text) >= 6:
                    best_text, best_conf = ref_text, ref_conf

        final_text = self.format_indian_plate(best_text)

        annotated = image_bgr.copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(
            annotated,
            final_text,
            (x1, max(y1 - 12, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        return final_text, best_conf, cropped_plate, annotated

    def process(self, image_bgr, confidence_threshold=0.25):
        """Run the complete ANPR pipeline."""
        gray, filtered, edged = self.preprocess_image(image_bgr)
        plate_text, confidence, cropped_plate, annotated = self.detect_and_read(
            image_bgr, confidence_threshold
        )

        return {
            "plate_text": plate_text if plate_text else "Not Detected",
            "confidence": round(confidence * 100, 2),
            "annotated_image": annotated,
            "cropped_plate": cropped_plate,
            "gray_image": gray,
            "edged_image": edged,
        }