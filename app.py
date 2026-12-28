import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

# Resolve model paths relative to this app.py file.
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"

AGE_GENDER_MODEL_PATH = MODEL_DIR / "age_gender_model.keras"
HAIR_MODEL_PATH = MODEL_DIR / "fine_tuned_hair_model.keras"

AGE_MAX = 116
AGE_IMAGE_SIZE = (128, 128)
HAIR_IMAGE_SIZE = (160, 160)


def load_models():
    """Load the two trained models once when the application starts."""
    missing_files = [
        str(path)
        for path in (AGE_GENDER_MODEL_PATH, HAIR_MODEL_PATH)
        if not path.is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Required model file(s) not found:\n" + "\n".join(missing_files)
        )

    age_gender_model = tf.keras.models.load_model(
        AGE_GENDER_MODEL_PATH,
        compile=False
    )
    hair_model = tf.keras.models.load_model(
        HAIR_MODEL_PATH,
        compile=False
    )
    return age_gender_model, hair_model


# Load once, not on every prediction.
age_gender_model, hair_model = load_models()


def predict_combined(image):
    """
    Predict age and gender presentation.
    For predicted ages 20-30 inclusive, apply the assignment's
    hair-based override rule.
    """
    if image is None:
        raise ValueError("Please upload or capture an image.")

    if isinstance(image, (str, Path)):
        image = Image.open(image)
    image = image.convert("RGB")

    # Match the preprocessing used in the Kaggle notebook.
    age_image = image.resize(AGE_IMAGE_SIZE)
    age_array = np.asarray(age_image, dtype=np.float32) / 255.0
    age_array = np.expand_dims(age_array, axis=0)

    predictions = age_gender_model.predict(age_array, verbose=0)

    if isinstance(predictions, dict):
        age_value = float(np.asarray(predictions["age_output"]).reshape(-1)[0])
        gender_value = float(np.asarray(predictions["gender_output"]).reshape(-1)[0])
    else:
        age_value = float(np.asarray(predictions[0]).reshape(-1)[0])
        gender_value = float(np.asarray(predictions[1]).reshape(-1)[0])

    predicted_age = int(round(age_value * AGE_MAX))
    original_gender = "Female" if gender_value >= 0.5 else "Male"

    final_gender = original_gender
    hair_result = "Not applicable"
    rule_applied = False

    if 20 <= predicted_age <= 30:
        hair_image = image.resize(HAIR_IMAGE_SIZE)
        hair_array = np.asarray(hair_image, dtype=np.float32)
        hair_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            hair_array
        )
        hair_array = np.expand_dims(hair_array, axis=0)

        hair_probability = float(
            np.asarray(hair_model.predict(hair_array, verbose=0)).reshape(-1)[0]
        )

        hair_result = "Long Hair" if hair_probability >= 0.5 else "Short Hair"
        final_gender = "Female" if hair_probability >= 0.5 else "Male"
        rule_applied = True

    return {
        "Predicted Age": predicted_age,
        "Original Gender Prediction": original_gender,
        "Hair Classification": hair_result,
        "Final Gender Prediction": final_gender,
        "Age-Based Rule Applied": rule_applied,
    }


def run_detector(image):
    try:
        return predict_combined(image)
    except Exception as error:
        return {"Error": str(error)}


with gr.Blocks(title="AI Age, Gender and Hair Detector") as demo:
    gr.Markdown(
        """
        # AI-Based Age, Gender and Hair Detection System

        Upload an image or use your webcam to test the trained models.

        **Assignment rule:** for predicted ages 20-30 inclusive, long hair
        maps to Female and short hair maps to Male. Outside this age range,
        the original model prediction is retained.

        **Limitation:** this is an assignment-specific classification rule.
        Hair length does not determine a person's actual gender identity.
        """
    )

    input_image = gr.Image(
        type="pil",
        sources=["upload", "webcam"],
        label="Upload or Capture Face Image",
    )
    detect_button = gr.Button("Detect", variant="primary")
    output = gr.JSON(label="Detection Results")

    detect_button.click(
        fn=run_detector,
        inputs=input_image,
        outputs=output,
    )


if __name__ == "__main__":
    demo.launch()
