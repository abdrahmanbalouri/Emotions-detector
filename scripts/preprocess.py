import os
import sys
import cv2
import argparse


OUTPUT_DIR = "results/preprocessing_test"

CASCADE_PATH = cv2.data.haarcascades + \
    "haarcascade_frontalface_default.xml"


def preprocess_video(input_video):
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    face_detector = cv2.CascadeClassifier(
        CASCADE_PATH
    )

    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {input_video}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        raise RuntimeError(
            "Could not determine video FPS."
        )

    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    duration = frame_count / fps

    print(f"Video: {input_video}")
    print(f"FPS: {fps:.2f}")
    print(f"Duration: {duration:.2f}s")

    saved = 0
    next_second = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        current_frame = int(
            cap.get(cv2.CAP_PROP_POS_FRAMES)
        )

        current_second = current_frame / fps

        if current_second < next_second:
            continue

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) == 0:
            continue

        x, y, w, h = max(
            faces,
            key=lambda rect: rect[2] * rect[3]
        )

        face = gray[
            y:y + h,
            x:x + w
        ]

        face = cv2.resize(
            face,
            (48, 48)
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            f"image{saved}.png"
        )

        cv2.imwrite(
            output_path,
            face
        )

        print(f"Saved: {output_path}")

        saved += 1
        next_second += 1

    cap.release()

    print(f"\nTotal images saved: {saved}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract face images from a video."
    )

    parser.add_argument(
        "video",
        help="Path to the input video"
    )

    args = parser.parse_args()

    preprocess_video(args.video)


if __name__ == "__main__":
    main()