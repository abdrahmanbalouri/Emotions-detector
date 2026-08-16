import cv2
import numpy as np
import tensorflow as tf


MODEL_PATH = "results/model/final_emotion_model.keras"

EMOTIONS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}


CASCADE_PATH = cv2.data.haarcascades + \
    "haarcascade_frontalface_default.xml"


def preprocess_face(face):
    gray = cv2.cvtColor(
        face,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.resize(
        gray,
        (48, 48)
    )

    gray = gray.astype(
        "float32"
    )

    gray = gray / 255.0

    gray = np.expand_dims(
        gray,
        axis=-1
    )

    gray = np.expand_dims(
        gray,
        axis=0
    )

    return gray


def main():
    print("Loading model...")

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    face_detector = cv2.CascadeClassifier(
        CASCADE_PATH
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError(
            "Could not open webcam."
        )

    print("Reading video stream...")
    print("Press Q to quit.")

    frame_counter = 0

    while True:
        ret, frame = camera.read()

        if not ret:
            print(
                "Could not read frame."
            )
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        for x, y, w, h in faces:

            face = frame[
                y:y + h,
                x:x + w
            ]

            input_face = preprocess_face(
                face
            )

            predictions = model.predict(
                input_face,
                verbose=0
            )[0]

            emotion_id = int(
                np.argmax(predictions)
            )

            emotion = EMOTIONS[
                emotion_id
            ]

            probability = float(
                predictions[emotion_id]
            )

            percentage = probability * 100

            label = (
                f"{emotion}: "
                f"{percentage:.1f}%"
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (255, 0, 0),
                2
            )

            cv2.putText(
                frame,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2
            )

            if frame_counter % 30 == 0:
                print(
                    f"Emotion: {emotion} "
                    f"| Probability: "
                    f"{percentage:.2f}%"
                )

        cv2.imshow(
            "Emotion Detector",
            frame
        )

        frame_counter += 1

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    camera.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()