import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. Load Dataset
# ==========================================

X = np.load("X.npy")
y = np.load("y.npy")

print("Dataset loaded.")
print("X shape:", X.shape)
print("y shape:", y.shape)


# ==========================================
# 2. Prepare Data
# ==========================================

# Add CNN channel dimension
X = X[..., np.newaxis]

# Convert labels 1-8 → 0-7
y = y - 1

# One-hot encoding
y = to_categorical(
    y,
    num_classes=8
)


# ==========================================
# 3. Same Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 4. Load Trained Model
# ==========================================

model = load_model(
    "models/speech_emotion_cnn.keras"
)

print("\nModel loaded successfully.")


# ==========================================
# 5. Generate Predictions
# ==========================================

predictions = model.predict(
    X_test,
    verbose=1
)

y_pred = np.argmax(
    predictions,
    axis=1
)

y_true = np.argmax(
    y_test,
    axis=1
)


# ==========================================
# 6. Emotion Labels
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
# 7. Classification Report
# ==========================================

print("\n===================================")
print("Classification Report")
print("===================================\n")

report = classification_report(
    y_true,
    y_pred,
    target_names=emotion_names
)

print(report)


# Save report
with open(
    "classification_report.txt",
    "w"
) as file:

    file.write(report)


# ==========================================
# 8. Confusion Matrix
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(
    figsize=(10, 8)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=emotion_names,
    yticklabels=emotion_names
)

plt.title(
    "Speech Emotion Recognition - Confusion Matrix"
)

plt.xlabel(
    "Predicted Emotion"
)

plt.ylabel(
    "Actual Emotion"
)

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png"
)

plt.show()