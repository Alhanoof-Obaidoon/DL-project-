
# Import libraries

import streamlit as st
import numpy as np
import tensorflow as tf

from PIL import Image
from pathlib import Path


# App Information

st.title("🌸 Flower Classification Using CNN")

st.header("Developed by: Alhanoof Obaidoon & Madiha Zabanoot")

st.header("Course: CSDS4208 - Deep Learning")

app_desc = """
This application uses a Convolutional Neural Network (CNN)
to classify flower images into five categories:
Daisy, Dandelion, Rose, Sunflower and Tulip.

Upload a flower image to identify its category.
"""

st.write(app_desc)


# Flower categories

class_names = [
    "Daisy",
    "Dandelion",
    "Rose",
    "Sunflower",
    "Tulip"
]


# Load the trained CNN model

model_path = Path(__file__).resolve().parent / "flower_model.keras"

model = tf.keras.models.load_model(str(model_path))


# Function for uploading an image

def upload_file():

    uploaded_file = st.file_uploader(
        "Choose a flower image...",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        uploaded_image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            uploaded_image,
            caption="Uploaded Flower",
            width=350
        )

        return uploaded_file, uploaded_image

    else:

        return None, None


# Function for classifying an image

def classify_image(uploaded_image, model):

    # Resize the image

    uploaded_image = uploaded_image.resize((180, 180))

    # Convert image into an array

    x = np.array(uploaded_image, dtype=np.float32)

    # Add batch dimension

    x = np.expand_dims(x, axis=0)

    # Make prediction

    predictions = model.predict(x, verbose=0)

    predicted_index = np.argmax(predictions[0])

    flower_name = class_names[predicted_index]

    confidence = predictions[0][predicted_index]

    # Display the prediction result

    st.subheader("Classification Result")

    st.success(f"Predicted Flower: {flower_name}")

    st.write(f"Confidence Score: {confidence * 100:.2f}%")

    st.progress(float(confidence))


# Image Upload

st.subheader("Flower Image Upload")

uploaded_file, uploaded_image = upload_file()


# Classify the uploaded image

if uploaded_file is not None:

    st.write("File Name:", uploaded_file.name)

    if st.button("Classify Flower"):

        classify_image(uploaded_image, model)

else:

    st.info("Please upload a flower image.")
