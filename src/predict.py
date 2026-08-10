import librosa
import numpy as np
from tensorflow.keras.models import load_model


# ==========================================
# Model
# ==========================================

MODEL_PATH = "models/speech_emotion_cnn.keras"

model = load_model(MODEL_PATH)


# ==========================================
# Emotion Labels
# ==========================================

emotion_names = [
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
# MFCC Extraction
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

    # Extract MFCC
    mfcc = extract_mfcc(audio_path)

    # Add batch and channel dimensions
    mfcc = mfcc[
        np.newaxis,
        ...,
        np.newaxis
    ]

    # Model prediction
    predictions = model.predict(
        mfcc,
        verbose=0
    )[0]

    # Get predicted emotion
    predicted_index = np.argmax(
        predictions
    )

    emotion = emotion_names[
        predicted_index
    ]

    confidence = (
        predictions[predicted_index] * 100
    )

    return emotion, confidence, predictions


# ==========================================
# Test Prediction
# ==========================================

if __name__ == "__main__":

    audio_path = (
        "dataset/"
        "audio_speech_actors_01-24/"
        "Actor_01/"
        "03-01-01-01-01-01-01.wav"
    )

    emotion, confidence, predictions = (
        predict_emotion(audio_path)
    )

    print("\n===================================")
    print("Speech Emotion Recognition")
    print("===================================")

    print(
        f"\nPredicted Emotion: {emotion}"
    )

    print(
        f"Confidence: {confidence:.2f}%"
    )

    print("\nAll Emotion Probabilities:")

    for i, name in enumerate(
        emotion_names
    ):

        print(
            f"{name:10s}: "
            f"{predictions[i] * 100:.2f}%"
        )