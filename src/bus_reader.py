import cv2
import numpy as np
import re
from ultralytics import YOLO
import easyocr


class BusReader:
    def __init__(self, model_path=r"C:\Users\kusha\OneDrive\Desktop\capstone\bus\runs\detect\train\weights\best.pt"):
        # Load YOLO model
        self.model = YOLO(model_path)

        # Load EasyOCR reader (done once)
        self.reader = easyocr.Reader(['en'], gpu=False)

    # -----------------------------------------------------------
    # PREPROCESSING
    # -----------------------------------------------------------
    def preprocess(self, crop):
        """
        Best preprocessing for LED bus numbers
        """
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)

        # Otsu thresholding (best from your tests)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return thresh

    # -----------------------------------------------------------
    # EASY-OCR DIGIT READER
    # -----------------------------------------------------------
    def read_with_easyocr(self, crop):
        processed = self.preprocess(crop)
        result = self.reader.readtext(
            processed,
            allowlist='0123456789',
            detail=0
        )

        if result:
            text = ''.join(result)
            text = re.sub(r'[^0-9]', '', text)
            return text

        return ""

    # -----------------------------------------------------------
    # MAIN BUS NUMBER RECOGNIZER
    # -----------------------------------------------------------
    def read_bus_number(self, prediction):
        """
        Called from main.py whenever bus model has higher confidence.
        The prediction object is YOLO results from main.py
        """
        boxes = prediction.boxes
        if len(boxes) == 0:
            return "No bus detected"

        # First detection
        b = boxes[0]
        x1, y1, x2, y2 = map(int, b.xyxy[0])

        # Crop the number → right 25% of detected panel
        panel_width = x2 - x1
        digit_x1 = x1 + int(panel_width * 0.75)
        crop = prediction.orig_img[y1:y2, digit_x1:x2]

        # OCR
        bus_number = self.read_with_easyocr(crop)

        if bus_number == "":
            return "Could not read bus number"

        return f"{bus_number}"

    # -----------------------------------------------------------
    # DIRECT IMAGE INPUT (Optional)
    # -----------------------------------------------------------
    def read_from_image(self, image_path):
        """
        Optional helper for standalone usage:
        bus_reader.read_from_image("image.jpg")
        """
        img = cv2.imread(image_path)
        if img is None:
            return "Image not found"

        results = self.model(img)[0]
        return self.read_bus_number(results)
