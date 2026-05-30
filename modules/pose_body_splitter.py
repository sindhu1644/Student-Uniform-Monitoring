import cv2
import mediapipe as mp

# Initialize MediaPipe Pose ONCE
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def split_body(person_img):
    """
    Splits a person image into upper and lower body using MediaPipe Pose.

    Args:
        person_img (numpy array): BGR cropped person image

    Returns:
        upper_body (numpy array) or None
        lower_body (numpy array) or None
    """

    h, w, _ = person_img.shape

    # Convert BGR → RGB (IMPORTANT)
    rgb = cv2.cvtColor(person_img, cv2.COLOR_BGR2RGB)

    results = pose.process(rgb)

    if not results.pose_landmarks:
        return None, None

    # Get hip landmarks
    left_hip = results.pose_landmarks.landmark[23]
    right_hip = results.pose_landmarks.landmark[24]

    # Convert normalized y → pixel y
    hip_y = int(((left_hip.y + right_hip.y) / 2) * h)

    # Slight upward offset (better shirt coverage)
    offset = int(0.08 * h)
    waist_y = max(0, hip_y - offset)

    # Boundary check
    if waist_y <= 0 or waist_y >= h:
        return None, None

    upper_body = person_img[:waist_y, :]
    lower_body = person_img[waist_y:, :]

    # Safety check
    if upper_body.size == 0 or lower_body.size == 0:
        return None, None

    return upper_body, lower_body
