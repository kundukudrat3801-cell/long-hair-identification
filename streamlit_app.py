
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"

AGE_MAX = 116
AGE_IMAGE_SIZE = (128, 128)
HAIR_IMAGE_SIZE = (160, 160)


@st.cache_resource(show_spinner="Loading trained models...")
def load_models():
    age_model = tf.keras.models.load_model(
        MODEL_DIR / "age_gender_model.keras",
        compile=False
    )
    hair_model = tf.keras.models.load_model(
        MODEL_DIR / "fine_tuned_hair_model.keras",
        compile=False
    )
    return age_model, hair_model


def predict_combined(image):
    age_model, hair_model = load_models()
    image = image.convert("RGB")

    age_array = np.asarray(
        image.resize(AGE_IMAGE_SIZE), dtype=np.float32
    ) / 255.0
    age_array = np.expand_dims(age_array, axis=0)

    predictions = age_model.predict(age_array, verbose=0)

    if isinstance(predictions, dict):
        age_value = float(np.asarray(
            predictions["age_output"]
        ).reshape(-1)[0])
        gender_value = float(np.asarray(
            predictions["gender_output"]
        ).reshape(-1)[0])
    else:
        age_value = float(np.asarray(
            predictions[0]
        ).reshape(-1)[0])
        gender_value = float(np.asarray(
            predictions[1]
        ).reshape(-1)[0])

    age = int(round(age_value * AGE_MAX))
    original_gender = "Female" if gender_value >= 0.5 else "Male"

    final_gender = original_gender
    hair_result = "Not applicable"
    rule_applied = False

    if 20 <= age <= 30:
        hair_array = np.asarray(
            image.resize(HAIR_IMAGE_SIZE), dtype=np.float32
        )
        hair_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            hair_array
        )
        hair_array = np.expand_dims(hair_array, axis=0)

        probability = float(
            hair_model.predict(hair_array, verbose=0).reshape(-1)[0]
        )

        hair_result = "Long Hair" if probability >= 0.5 else "Short Hair"
        final_gender = "Female" if probability >= 0.5 else "Male"
        rule_applied = True

    return {
        "Predicted Age": age,
        "Original Gender Prediction": original_gender,
        "Hair Classification": hair_result,
        "Final Gender Prediction": final_gender,
        "Age-Based Rule Applied": rule_applied
    }


st.set_page_config(
    page_title="AI Age and Gender Detector",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI-Based Age, Gender and Hair Detector")
st.write("Upload an image or capture a photo using your webcam.")

st.info(
    "Assignment rule: for predicted ages 20–30, "
    "long hair maps to Female and short hair maps to Male. "
    "Outside this range, the original model prediction is retained. "
    "This is an assignment-specific rule, not a determination of gender identity."
)

uploaded_image = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

camera_image = st.camera_input("Or capture an image")

image_file = (
    camera_image if camera_image is not None else uploaded_image
)

if image_file is not None:
    image = Image.open(image_file).convert("RGB")
    st.image(image, caption="Selected image", use_container_width=True)

    if st.button("Detect", type="primary"):
        try:
            with st.spinner("Analysing image..."):
                result = predict_combined(image)

            st.subheader("Detection Results")
            st.metric("Predicted Age", result["Predicted Age"])
            st.write(
                "**Original Gender Prediction:**",
                result["Original Gender Prediction"]
            )
            st.write(
                "**Hair Classification:**",
                result["Hair Classification"]
            )
            st.success(
                "Final Prediction: " +
                result["Final Gender Prediction"]
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")
