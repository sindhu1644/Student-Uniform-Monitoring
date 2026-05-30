import streamlit as st
import cv2
import numpy as np
from PIL import Image

# ================= MODULE IMPORTS ================= #
from modules.person_preposessor import detect_and_crop
from modules.pose_body_splitter import split_body
from modules.uniform_classifier import classify_uniform
from modules.logo_id_detector import detect_logo_id
from modules.visualizer import (
    evaluate_compliance,
    draw_result
)

# ================= STREAMLIT CONFIG ================= #
st.set_page_config(
    page_title="Student Uniform Compliance System",
    layout="centered"
)

st.title("🎓 Student Uniform Compliance Monitoring")
st.write(
    "Upload an image to automatically detect students and "
    "check uniform compliance using AI."
)

# ================= IMAGE UPLOADER ================= #
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # ---------- Load Image ----------
    image_pil = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image_pil)

    # Convert RGB → BGR (internal pipeline format)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    st.subheader("📷 Original Image")
    st.image(image_pil, width=500)

    # ---------- PIPELINE START ----------
    persons, boxes = detect_and_crop(image_bgr)

    if len(persons) == 0:
        st.warning("No students detected in the image ❌")
    else:
        for person_img, box in zip(persons, boxes):

            # Module 2: Pose & Body Split
            upper, lower = split_body(person_img)
            if upper is None or lower is None:
                continue

            # Module 3: Uniform Classification
            shirt, s_conf, pant, p_conf = classify_uniform(upper, lower)

            # Module 4: Logo & ID Detection
            has_logo, has_id = detect_logo_id(upper)

            # Module 5: Compliance Decision
            status, missing = evaluate_compliance(
                shirt, pant, has_logo, has_id
            )

            # Draw result on main image
            image_bgr = draw_result(
                image_bgr,
                box,
                status,
                missing,
                shirt,
                pant
            )

        # ---------- DISPLAY RESULT ----------
        final_image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        st.subheader("✅ Compliance Result")
        st.image(final_image_rgb, width=500)

        st.success("Processing completed successfully 🎉")
