import os
import librosa
import numpy as np

# Path to RAVDESS dataset
DATASET_PATH = "dataset/audio_speech_actors_01-24"

# Emotion labels
emotion_map = {
    1: "neutral",
    2: "calm",
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fearful",
    7: "disgust",
    8: "surprised"
}


def extract_mfcc(audio_path):
    """
    Load an audio file and extract 40 MFCC features.
    All MFCCs are resized to 174 time frames.
    """

    audio, sample_rate = librosa.load(
        audio_path,
        sr=22050
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    # Make all samples the same size
    mfcc = librosa.util.fix_length(
        mfcc,
        size=174,
        axis=1
    )

    return mfcc


def create_dataset():

    X = []
    y = []

    print("Processing RAVDESS audio files...")

    for actor in sorted(os.listdir(DATASET_PATH)):

        actor_path = os.path.join(
            DATASET_PATH,
            actor
        )

        if not os.path.isdir(actor_path):
            continue

        for filename in sorted(os.listdir(actor_path)):

            if not filename.endswith(".wav"):
                continue

            audio_path = os.path.join(
                actor_path,
                filename
            )

            try:

                # Extract emotion code from filename
                emotion_code = int(
                    filename.split("-")[2]
                )

                # Extract MFCC features
                mfcc = extract_mfcc(audio_path)

                X.append(mfcc)
                y.append(emotion_code)

            except Exception as e:

                print(
                    f"Error processing {filename}: {e}"
                )

    X = np.array(X)
    y = np.array(y)

    print("\nDataset created successfully!")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # Save features
    np.save("X.npy", X)
    np.save("y.npy", y)

    print("\nFeatures saved as X.npy and y.npy")


if __name__ == "__main__":
    create_dataset()