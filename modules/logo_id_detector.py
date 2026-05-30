from ultralytics import YOLO

# ================= CONFIG ================= #
MODEL_PATH = "models/best (5).pt"
CONF_THRESHOLD = 0.5

# ================= LOAD MODEL ONCE ================= #
model = YOLO(MODEL_PATH)

# Exact class names from Roboflow
LOGO_CLASSES = ["logo", "v_logo"]
ID_CLASSES = ["idcard"]


def detect_logo_id(person_img):
    """
    Detects college logo and ID card on a person image.

    Args:
        person_img (numpy array): BGR cropped person image

    Returns:
        has_logo (bool)
        has_id_card (bool)
    """

    has_logo = False
    has_id_card = False

    results = model(person_img, conf=CONF_THRESHOLD, verbose=False)

    if results[0].boxes is None:
        return has_logo, has_id_card

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id].lower()

        if class_name in LOGO_CLASSES:
            has_logo = True

        if class_name in ID_CLASSES:
            has_id_card = True

    return has_logo, has_id_card
