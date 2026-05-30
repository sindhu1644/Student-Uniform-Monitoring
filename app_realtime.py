import streamlit as st
import cv2
import numpy as np
import tempfile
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
st.set_page_config(page_title="Real-Time Uniform Monitoring", layout="wide")
st.title("🎥 Real-Time Student Uniform Compliance Monitoring")

# ================= SOURCE SELECTION ================= #
source_type = st.selectbox(
    "Select Input Source",
    ["Webcam", "IP Camera", "Video File"]
)

run = st.checkbox("▶ Start Monitoring")

# ================= SOURCE CONFIG ================= #
video_source = None

if source_type == "Webcam":
    video_source = 0

elif source_type == "IP Camera":
    ip_url = st.text_input(
        "Enter IP Camera URL",
        placeholder="rtsp:// or http://"
    )
    if ip_url:
        video_source = ip_url

elif source_type == "Video File":
    uploaded_video = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov", "mkv"]
    )
    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        video_source = tfile.name

frame_placeholder = st.empty()

# ================= REAL-TIME LOOP ================= #
if run and video_source is not None:
    cap = cv2.VideoCapture(video_source)

    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        persons, boxes = detect_and_crop(frame)

        for person_img, box in zip(persons, boxes):

            upper, lower = split_body(person_img)
            if upper is None or lower is None:
                continue

            # Reduce load: run heavy models every 3 frames
            if frame_count % 3 == 0:
                shirt, s_conf, pant, p_conf = classify_uniform(upper, lower)
                has_logo, has_id = detect_logo_id(person_img)
            else:
                continue

            status, missing = evaluate_compliance(
                shirt, pant, has_logo, has_id
            )

            frame = draw_result(
                frame, box, status, missing, shirt, pant
            )

        # Convert for Streamlit display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB")

    cap.release()
    st.warning("Stream ended")
