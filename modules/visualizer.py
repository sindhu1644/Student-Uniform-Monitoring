import cv2


def evaluate_compliance(shirt_label, pant_label, has_logo, has_id):
    """
    Apply rule-based compliance logic.
    """

    missing = []

    if shirt_label == "non_uniform":
        missing.append("Shirt")

    if pant_label == "non_uniform":
        missing.append("Pant")

    if not has_logo:
        missing.append("Logo")

    if not has_id:
        missing.append("ID Card")

    status = "COMPLIANT" if len(missing) == 0 else "NON-COMPLIANT"

    return status, missing


def draw_result(image, box, status, missing, shirt_label, pant_label):
    """
    Draw bounding box and compliance result on image.
    """

    x1, y1, x2, y2 = box

    if status == "COMPLIANT":
        color = (0, 255, 0)  # Green
        label = "COMPLIANT"
    else:
        color = (0, 0, 255)  # Red
        label = f"NON-COMPLIANT: {', '.join(missing)}"

    # Draw box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    # Main label
    cv2.putText(
        image,
        label,
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

    # Optional: uniform details
    detail_text = f"Shirt: {shirt_label}, Pant: {pant_label}"
    cv2.putText(
        image,
        detail_text,
        (x1, y2 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1
    )

    return image
