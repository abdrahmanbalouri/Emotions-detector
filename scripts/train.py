import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    BatchNormalization,
    Dropout,
    Flatten,
    Dense
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    TensorBoard,
    ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam


DATA_PATH = "data/train.csv"
MODEL_DIR = "results/model"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "final_emotion_model.keras"
)

ARCH_PATH = os.path.join(
    MODEL_DIR,
    "final_emotion_model_arch.txt"
)

CURVE_PATH = os.path.join(
    MODEL_DIR,
    "learning_curves.png"
)

LOG_DIR = "logs/emotion_cnn"


os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("logs", exist_ok=True)


EMOTIONS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}


def load_data():
    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())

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


def create_model():
    model = Sequential([
        Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same",
            input_shape=(48, 48, 1)
        ),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.30),

        Conv2D(
            256,
            (3, 3),
            activation="relu",
            padding="same"
        ),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.30),

        Flatten(),

        Dense(
            256,
            activation="relu"
        ),
        BatchNormalization(),
        Dropout(0.5),

        Dense(
            7,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer=Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def save_architecture(model):
    with open(ARCH_PATH, "w") as file:
        model.summary(print_fn=lambda x: file.write(x + "\n"))

        file.write("\n\nEmotion classes:\n")

        for index, emotion in EMOTIONS.items():
            file.write(
                f"{index}: {emotion}\n"
            )


def plot_learning_curves(history):
    accuracy = history.history["accuracy"]
    val_accuracy = history.history["val_accuracy"]

    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    epochs = range(1, len(accuracy) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.plot(
        epochs,
        accuracy,
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        val_accuracy,
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)

    plt.plot(
        epochs,
        loss,
        label="Training Loss"
    )

    plt.plot(
        epochs,
        val_loss,
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        CURVE_PATH,
        dpi=150
    )

    plt.close()


def main():
    print("Loading dataset...")

    X, y = load_data()

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=42,
        stratify=y
    )

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)

    model = create_model()

    model.summary()

    save_architecture(model)

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),

        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),

        TensorBoard(
            log_dir=LOG_DIR,
            histogram_freq=1
        )
    ]

    print("\nStarting training...\n")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(
            X_val,
            y_val
        ),
        epochs=50,
        batch_size=64,
        callbacks=callbacks,
        verbose=1
    )

    print("\nEvaluating model...")

    loss, accuracy = model.evaluate(
        X_val,
        y_val,
        verbose=0
    )

    print(
        f"Validation accuracy: {accuracy * 100:.2f}%"
    )

    plot_learning_curves(history)

    print("\nFiles generated:")
    print(MODEL_PATH)
    print(ARCH_PATH)
    print(CURVE_PATH)
    print(LOG_DIR)


if __name__ == "__main__":
    main()