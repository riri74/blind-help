import cv2
import numpy as np
import easyocr
import pytesseract
import re

class PriceReader:
    def __init__(self):
        self.reader = easyocr.Reader(['en'], gpu=False)

    # ======================================================
    # STEP 1 — PRICE REGION LOCALIZATION
    # ======================================================
    def locate_price_region(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # Strong edge detection
        edges = cv2.Canny(blur, 80, 200)

        # Morph closing to merge text blocks
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        price_candidates = []

        for c in contours:
            x, y, w, h = cv2.boundingRect(c)

            # Reject tiny regions
            if w * h < 500:
                continue

            # Reject tall regions
            if h > w:
                continue

            # Likely price region
            roi = img[y:y+h, x:x+w]
            price_candidates.append(roi)

        return price_candidates if price_candidates else [img]

    # ======================================================
    # STEP 2 — OCR PREPROCESSING
    # ======================================================
    def preprocess(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

        gray = cv2.convertScaleAbs(gray, alpha=1.8, beta=30)

        denoised = cv2.fastNlMeansDenoising(gray, h=18)

        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        sharp = cv2.filter2D(denoised, -1, kernel)

        thresh = cv2.adaptiveThreshold(
            sharp, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31, 8
        )

        return thresh

    # ======================================================
    # STEP 3 — MULTI-ENGINE OCR
    # ======================================================
    def ocr_easy(self, img):
        try:
            results = self.reader.readtext(img, detail=0, allowlist="0123456789₹$.,/-Rs")
            return results
        except:
            return []

    def ocr_tesseract(self, img):
        config = "--psm 7 -c tessedit_char_whitelist=0123456789₹$.,/-Rs"
        text = pytesseract.image_to_string(img, config=config)
        return [text.strip()]

    # ======================================================
    # STEP 4 — SMART POST-PROCESSING
    # ======================================================
    def extract_price(self, text):
        if not text:
            return None

        # Remove spaces
        text = text.replace(" ", "")

        # Extract numeric patterns
        match = re.search(r"(\d{2,5})", text)
        if match:
            return match.group(1)

        return None

    def correct_price(self, price):
        if price is None:
            return None

        corrected = (
            price.replace("O", "0")
                 .replace("o", "0")
                 .replace("I", "1")
                 .replace("l", "1")
                 .replace("S", "5")
        )

        # Fix common OCR swaps
        swaps = {
            '9': '1',
            '3': '1',
            '6': '4',
            '8': '0'
        }

        final = "".join(swaps.get(ch, ch) for ch in corrected)

        return final

    # ======================================================
    # MAIN FUNCTION
    # ======================================================
    def read_price(self, img):
        regions = self.locate_price_region(img)

        best_price = None

        for region in regions:
            processed = self.preprocess(region)

            easy_results = self.ocr_easy(processed)
            tess_results = self.ocr_tesseract(processed)

            all_results = easy_results + tess_results

            for text in all_results:
                extracted = self.extract_price(text)
                cleaned = self.correct_price(extracted)

                if cleaned:
                    # Pick lowest value if multiple (prices are usually small)
                    if best_price is None or int(cleaned) < int(best_price):
                        best_price = cleaned

        return f"Price Tag: {best_price}" if best_price else None
