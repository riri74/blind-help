class CurrencyReader:
    def __init__(self):
        pass

    def read_denomination(self, prediction):
        boxes = prediction.boxes
        if len(boxes) == 0:
            return "No currency detected"

        cls_id = int(boxes[0].cls[0])
        conf = float(boxes[0].conf[0])

        # Map model classes to denominations
        mapping = {
            0: "10 INR",
            1: "20 INR",
            2: "50 INR",
            3: "100 INR",
            4: "200 INR",
            5: "500 INR",
            6: "2000 INR"
        }

        return f"Detected Currency: {mapping.get(cls_id, 'Unknown')} (Conf: {conf:.2f})"
