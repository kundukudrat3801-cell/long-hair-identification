# Long Hair Identification: Real-Time Age and Gender Detector


## 🚀 Live Demo

Try the deployed application here:

👉 [Launch AI Age, Gender & Hair Detector](https://long-hair-identification-zhesqcomv5fn893eykhy8z.streamlit.app/)

**Note:** The application is hosted on Streamlit Community Cloud. It may take a few moments to wake up after inactivity.


## Project Overview

This project is a deep learning application developed using Python,
TensorFlow, Keras and Gradio.

It predicts age and gender presentation from an image and classifies
hair as long or short for the specified age group.

The application supports both image upload and webcam input.

## Project Workflow

1. Capture an image using upload or webcam.
2. Predict age and gender using the age-gender model.
3. If predicted age is between 20 and 30 inclusive, classify hair.
4. Apply the assignment-specific rule:
   - Long hair: Female
   - Short hair: Male
5. Outside this age range, retain the original gender prediction.

Note: This override is an assignment-specific rule. Hair length
does not determine a person's actual gender identity.

## Models

- Age and gender prediction: MobileNetV2-based model.
- Hair classification: Fine-tuned MobileNetV2-based model.

## Technologies

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Gradio

## Model Performance

### Age and Gender Model
- Gender accuracy: 83.77%
- Age MAE: 9.53 years

### Hair Classification Model
- Initial test accuracy: 81.33%
- Fine-tuned test accuracy: 86.67%
- Test samples: 75

## Dataset

The age and gender model uses the UTKFace dataset.

The hair classification model uses a manually labelled subset
of 500 images.

## Project Structure

- models/
  - age_gender_model.keras
  - fine_tuned_hair_model.keras
- labels/
  - final_hair_labels.csv
- results/
  - age_gender_metrics.txt
  - hair_model_results.txt
  - project_metrics.json

## Application Status

The Gradio interface was tested successfully with image upload
and webcam capture in the Kaggle environment.

The temporary Gradio public link is not a permanent deployment.

## Author

Kudrat Kundu
