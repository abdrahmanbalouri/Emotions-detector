import os
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, classification_report

import tensorflow as tf


MODEL_PATH = "results/model/final_emotion_model.keras"

DATA_PATH = "data/test_with_emotions.csv"


EMOTIONS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}


def load_test_data():
    df = pd.read_csv(DATA_PATH)

    pixels = df["pixels"].str.split(
        " ",
        expand=True
    ).values.astype("float32")

    pixels = pixels / 255.0

    X = pixels.reshape(
        -1,
        48,
        48,
        1
    )

    y = df["emotion"].values

    return X, y


def main():
    print("Loading model...")

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print("Loading test dataset...")

    X_test, y_test = load_test_data()

    print(
        "Test samples:",
        len(X_test)
    )

    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    print(
        f"\nAccuracy on test set: "
        f"{accuracy * 100:.2f}%"
    )

    predictions = model.predict(
        X_test,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    print("\nClassification report:\n")

    print(
        classification_report(
            y_test,
            predicted_classes,
            target_names=[
                EMOTIONS[i]
                for i in range(7)
            ]
        )
    )


if __name__ == "__main__":
    main()