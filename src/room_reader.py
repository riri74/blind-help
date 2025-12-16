import cv2
import easyocr
import numpy as np
import re

class RoomReader:
    def __init__(self):
        self.ocr = easyocr.Reader(['en'], gpu=False)

    # ---------------------------------------
    # Preprocessing for room numbers
    # ---------------------------------------
    def preprocess(self, img):
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Increase contrast
        gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=20)

        # Reduce noise
        gray = cv2.fastNlMeansDenoising(gray, h=10)

        # Sharpen text
        kernel = np.array([[0, -1, 0],
                           [-1, 5,-1],
                           [0, -1, 0]])
        sharp = cv2.filter2D(gray, -1, kernel)

        # Adaptive threshold
        thresh = cv2.adaptiveThreshold(
            sharp, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 8
        )

        return thresh

    # ---------------------------------------
    # Room number recognition
    # ---------------------------------------
    def read_room(self, img):
        processed = self.preprocess(img)

        results = self.ocr.readtext(processed, detail=0, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")

        patterns = [
            r"[A-Za-z]?\d{2,4}",   # A202, 321, 105, G05
            r"\d{1,3}[A-Za-z]",    # 12B, 101A
        ]

        for text in results:
            clean = re.sub(r"[^A-Za-z0-9]", "", text)

            # ---------------------------------------------
            # 1️⃣ Reject numbers found near DEPT / STYLE / CLASS / COLOR
            # ---------------------------------------------
            if clean in ["DEPT", "CLASS", "STYLE", "COLOR", "SIZE"]:
                continue
            if any(keyword in text.upper() for keyword in ["DEPT", "CLASS", "STYLE", "COLOR", "SIZE"]):
                continue

            # ---------------------------------------------
            # 2️⃣ Reject numbers longer than 3 digits (room numbers rarely 4 digits)
            # ---------------------------------------------
            if clean.isdigit() and len(clean) > 3:
                continue

            # ---------------------------------------------
            # 3️⃣ Reject numbers that appear ABOVE a price (OCR reads from top)
            # ---------------------------------------------
            if clean.isdigit() and int(clean) > 200:  # 867, 967, 527227 etc.
                continue

            # ---------------------------------------------
            # 4️⃣ Now match valid room number patterns
            # ---------------------------------------------
            for pat in patterns:
                if re.fullmatch(pat, clean):
                    return f"Room Number: {clean}"

        return None
