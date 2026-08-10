import os

import librosa
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model


# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)


# ==========================================
# Emotion Labels
# ==========================================

EMOTION_NAMES = [
    "Neutral",
    "Calm",
    "Happy",
    "Sad",
    "Angry",
    "Fearful",
    "Disgust",
    "Surprised"
]


# ==========================================
# Load Model
# ==========================================

MODEL_PATH = "models/speech_emotion_cnn.keras"

@st.cache_resource
def load_emotion_model():
    return load_model(MODEL_PATH)


model = load_emotion_model()


# ==========================================
# MFCC Feature Extraction
# ==========================================

def extract_mfcc(audio_path):

    audio, sample_rate = librosa.load(
        audio_path,
        sr=22050
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    # Same dimensions used during training
    mfcc = librosa.util.fix_length(
        mfcc,
        size=174,
        axis=1
    )

    return mfcc


# ==========================================
# Emotion Prediction
# ==========================================

def predict_emotion(audio_path):

    mfcc = extract_mfcc(audio_path)

    # Add batch and channel dimensions
    mfcc = mfcc[
        np.newaxis,
        ...,
        np.newaxis
    ]

    predictions = model.predict(
        mfcc,
        verbose=0
    )[0]

    predicted_index = np.argmax(
        predictions
    )

    emotion = EMOTION_NAMES[
        predicted_index
    ]

    confidence = (
        predictions[predicted_index] * 100
    )

    return emotion, confidence, predictions


# ==========================================
# Application UI
# ==========================================

st.title("🎙️ Speech Emotion Recognition")

st.write(
    "Upload a speech recording and the deep learning "
    "model will predict the emotion expressed in the speech."
)

st.divider()


# ==========================================
# File Upload
# ==========================================

uploaded_file = st.file_uploader(
    "Upload a WAV audio file",
    type=["wav"]
)


if uploaded_file is not None:

    # Play uploaded audio
    st.audio(
        uploaded_file,
        format="audio/wav"
    )

    st.write(
        f"**File:** {uploaded_file.name}"
    )

    if st.button(
        "🔍 Predict Emotion",
        use_container_width=True
    ):

        temp_file = "temp_audio.wav"

        # Save uploaded file temporarily
        with open(
            temp_file,
            "wb"
        ) as file:

            file.write(
                uploaded_file.getbuffer()
            )

        try:

            emotion, confidence, predictions = (
                predict_emotion(temp_file)
            )

            # Main prediction
            st.success(
                f"🎯 Predicted Emotion: **{emotion}**"
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

            # Probability chart
            st.subheader(
                "Emotion Probabilities"
            )

            probability_data = {
                EMOTION_NAMES[i]:
                float(predictions[i] * 100)
                for i in range(
                    len(EMOTION_NAMES)
                )
            }

            st.bar_chart(
                probability_data
            )

        except Exception as e:

            st.error(
                f"Error processing audio: {e}"
            )

        finally:

            # Remove temporary file
            if os.path.exists(temp_file):

                os.remove(temp_file)


# ==========================================
# About the Project
# ==========================================

st.divider()

st.subheader("📌 About the Project")

st.write(
    """
    This project implements Speech Emotion Recognition
    using speech signal processing and deep learning.

    Audio features are extracted using Mel-Frequency
    Cepstral Coefficients (MFCCs). These features are
    then provided to a Convolutional Neural Network (CNN)
    for emotion classification.

    **Dataset:** RAVDESS

    **Features:** 40 MFCC coefficients

    **Model:** Convolutional Neural Network (CNN)

    **Emotions:** Neutral, Calm, Happy, Sad, Angry,
    Fearful, Disgust, and Surprised.
    """
)

st.caption(
    "Speech Emotion Recognition • RAVDESS • MFCC + CNN"
)