import cv2
from ultralytics import YOLO

# Load YOLO model once (important for performance)
person_model = YOLO("models/yolov8n.pt")

PERSON_CLASS_ID = 0  # COCO class id for person
CONF_THRESHOLD = 0.4


def detect_and_crop(image):
    """
    Detect persons in the image and crop them.

    Args:
        image (numpy array): BGR image

    Returns:
        cropped_persons (list): list of cropped person images
        boxes (list): list of bounding boxes (x1, y1, x2, y2)
    """

    cropped_persons = []
    boxes = []

    results = person_model(image, conf=CONF_THRESHOLD, verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls_id = int(box.cls[0])

            if cls_id != PERSON_CLASS_ID:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Safety check
            h, w, _ = image.shape
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            crop = image[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            cropped_persons.append(crop)
            boxes.append((x1, y1, x2, y2))

    return cropped_persons, boxes
