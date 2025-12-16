import cv2
from ultralytics import YOLO
from src.currency_reader import CurrencyReader
from src.bus_reader import BusReader
from src.price_reader import PriceReader
from src.room_reader import RoomReader


# =============================
# LOAD YOLO MODELS
# =============================
currency_model = YOLO(
    r"C:\Users\kusha\OneDrive\Desktop\capstone\currency\runs\detect\train\weights\best.pt"
)
bus_model = YOLO(
    r"C:\Users\kusha\OneDrive\Desktop\capstone\bus\runs\detect\train\weights\best.pt"
)

# =============================
# LOAD HANDLERS
# =============================
currency_reader = CurrencyReader()
bus_reader = BusReader(
    r"C:\Users\kusha\OneDrive\Desktop\capstone\bus\runs\detect\train\weights\best.pt"
)
price_reader = PriceReader()
room_reader = RoomReader()


# =====================================================
#  SHAPE-BASED VALIDATION TO FILTER FALSE CURRENCY
# =====================================================
def is_valid_currency_shape(box, img):
    """
    Rejects false YOLO currency detections based on:
    - Aspect ratio (currency is wide, not tall)
    - Area (currency is large relative to frame)
    """
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    w = x2 - x1
    h = y2 - y1

    if h == 0:
        return False

    aspect_ratio = w / h
    area = w * h
    img_area = img.shape[0] * img.shape[1]

    # Currency is always landscape oriented
    if aspect_ratio < 1.4:
        return False

    # Must be reasonably large
    if area < img_area * 0.05:
        return False

    return True


# =====================================================
#  MAIN CLASSIFICATION LOGIC
# =====================================================
def classify_and_route(image_path):

    img = cv2.imread(image_path)
    if img is None:
        return "Error: Image not found"

    # Use GPU if available
    cur_pred = currency_model.predict(img, verbose=False, device="cuda")[0]
    bus_pred = bus_model.predict(img, verbose=False, device="cuda")[0]

    # -------- Define valid classes --------
    valid_currency_classes = {0, 1, 2, 3, 4, 5, 6}
    valid_bus_class = 0

    # -------- Validate Currency Prediction --------
    cur_valid = (
        len(cur_pred.boxes) > 0 and
        int(cur_pred.boxes.cls[0]) in valid_currency_classes and
        is_valid_currency_shape(cur_pred.boxes[0], img)
    )

    # -------- Validate Bus Prediction --------
    bus_valid = (
        len(bus_pred.boxes) > 0 and
        int(bus_pred.boxes.cls[0]) == valid_bus_class
    )

    # Extract confidence
    cur_conf = float(cur_pred.boxes.conf[0]) if cur_valid else 0
    bus_conf = float(bus_pred.boxes.conf[0]) if bus_valid else 0

    print(f"Currency model → valid={cur_valid}, conf={cur_conf:.2f}")
    print(f"Bus model →      valid={bus_valid}, conf={bus_conf:.2f}")

    # =====================================================
    # DECISION MAKING
    # =====================================================
    if cur_valid and cur_conf > 0.45 and cur_conf > bus_conf:
        print("\nSelected → CURRENCY MODEL")
        return currency_reader.read_denomination(cur_pred)

    elif bus_valid and bus_conf > 0.45:
        print("\nSelected → BUS MODEL")
        return bus_reader.read_bus_number(bus_pred)

    # =====================================================
    # FALLBACK → OCR SYSTEM
    # =====================================================
    print("No valid YOLO detection → OCR fallback mode")

    # -------- ROOM NUMBER FIRST (VERY IMPORTANT) --------
    room_result = room_reader.read_room(img)
    if room_result:
        return room_result

    # -------- PRICE TAG SECOND --------
    price_result = price_reader.read_price(img)
    if price_result:
        return price_result

    return "Unable to classify the image."


# =============================
# MAIN EXECUTION
# =============================
if __name__ == "__main__":
    image_path = r"C:\Users\kusha\OneDrive\Desktop\capstone\room\WhatsApp Image 2025-12-03 at 19.22.11.jpeg"
    result = classify_and_route(image_path)
    print("RESULT:", result)
