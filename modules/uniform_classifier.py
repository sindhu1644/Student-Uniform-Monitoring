import cv2
import numpy as np
import tensorflow as tf

# ================= LOAD MODELS ONCE ================= #
shirt_model = tf.keras.models.load_model("models/shirt_classifier.h5")
pant_model = tf.keras.models.load_model("models/pant_classifier.h5")

# ================= CONFIG ================= #
IMG_SIZE = (224, 224)

SHIRT_CLASSES = ['uniform', 'red', 'green', 'non_uniform']
PANT_CLASSES = ['formal_uniform', 'jeans_uniform', 'non_uniform']


def preprocess(img_bgr):
    """
    Preprocess image exactly as done during training:
    BGR → RGB → resize → normalize → expand dims
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, IMG_SIZE)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img


def classify_uniform(upper_body, lower_body):
    """
    Classifies shirt and pant using CNN models.

    Args:
        upper_body (numpy array): BGR upper body image
        lower_body (numpy array): BGR lower body image

    Returns:
        shirt_label, shirt_confidence
        pant_label, pant_confidence
    """

    # ---------------- Shirt Prediction ---------------- #
    shirt_input = preprocess(upper_body)
    shirt_preds = shirt_model.predict(shirt_input, verbose=0)[0]

    shirt_idx = np.argmax(shirt_preds)
    shirt_label = SHIRT_CLASSES[shirt_idx]
    shirt_conf = float(shirt_preds[shirt_idx]) * 100

    # ---------------- Pant Prediction ---------------- #
    pant_input = preprocess(lower_body)
    pant_preds = pant_model.predict(pant_input, verbose=0)[0]

    pant_idx = np.argmax(pant_preds)
    pant_label = PANT_CLASSES[pant_idx]
    pant_conf = float(pant_preds[pant_idx]) * 100

    return shirt_label, shirt_conf, pant_label, pant_conf
