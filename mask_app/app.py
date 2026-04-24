import streamlit as st
import numpy as np
import cv2

st.title("Face Mask Detection")

file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if file is not None:
    # Read image
    file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    # Show image
    st.image(img, caption="Uploaded Image")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Get lower half of face (mask region)
    h, w = gray.shape
    lower_face = gray[int(h/2):h, :]

    # Calculate brightness
    mean_lower = np.mean(lower_face)

    # Decision logic (demo)
    if mean_lower < 110:
        st.success("With Mask 😷 (Demo Prediction)")
    else:
        st.error("Without Mask ❌ (Demo Prediction)")