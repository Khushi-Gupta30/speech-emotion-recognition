import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.utils import to_categorical


# ==========================================
# 1. Load extracted features
# ==========================================

X = np.load("X.npy")
y = np.load("y.npy")

print("Original X shape:", X.shape)
print("Original y shape:", y.shape)


# ==========================================
# 2. Prepare data for CNN
# ==========================================

# Add channel dimension
# (1440, 40, 174) → (1440, 40, 174, 1)

X = X[..., np.newaxis]

# Convert emotion labels:
# 1-8 → 0-7

y = y - 1

# One-hot encoding
y = to_categorical(
    y,
    num_classes=8
)

print("CNN X shape:", X.shape)
print("Encoded y shape:", y.shape)


# ==========================================
# 3. Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# ==========================================
# 4. Build CNN Model
# ==========================================

model = Sequential([

    Conv2D(
        32,
        kernel_size=(3, 3),
        activation="relu",
        input_shape=(40, 174, 1)
    ),

    MaxPooling2D(
        pool_size=(2, 2)
    ),

    Conv2D(
        64,
        kernel_size=(3, 3),
        activation="relu"
    ),

    MaxPooling2D(
        pool_size=(2, 2)
    ),

    Flatten(),

    Dense(
        128,
        activation="relu"
    ),

    Dropout(0.3),

    Dense(
        8,
        activation="softmax"
    )
])


# ==========================================
# 5. Compile Model
# ==========================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


print("\nModel Summary:")
model.summary()


# ==========================================
# 6. Train Model
# ==========================================

print("\nStarting training...")

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2
)


# ==========================================
# 7. Evaluate Model
# ==========================================

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\n===================================")
print("Model Evaluation")
print("===================================")

print(
    f"Test Accuracy: {test_accuracy:.4f}"
)

print(
    f"Test Loss: {test_loss:.4f}"
)


# ==========================================
# 8. Save Model
# ==========================================

model.save(
    "models/speech_emotion_cnn.keras"
)

print(
    "\nModel saved successfully!"
)


# ==========================================
# 9. Plot Training Accuracy
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title(
    "Training and Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()

plt.tight_layout()

plt.savefig(
    "training_accuracy.png"
)

plt.show()


# ==========================================
# 10. Plot Training Loss
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title(
    "Training and Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()

plt.tight_layout()

plt.savefig(
    "training_loss.png"
)

plt.show()