# 🎙️ Speech Emotion Recognition

A deep learning-based Speech Emotion Recognition (SER) system that predicts human emotions from speech audio.

## 📌 Project Overview

Speech Emotion Recognition is the process of identifying the emotional state of a speaker from their voice.

This project uses:

- RAVDESS dataset
- MFCC (Mel-Frequency Cepstral Coefficients) for feature extraction
- Convolutional Neural Network (CNN) for classification
- Streamlit for the web interface

The model classifies speech into 8 emotions:

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

---

## 🔄 Project Pipeline

```text
Audio File
    ↓
Audio Preprocessing
    ↓
MFCC Feature Extraction
    ↓
CNN Model
    ↓
Emotion Classification
    ↓
Predicted Emotion + Confidence