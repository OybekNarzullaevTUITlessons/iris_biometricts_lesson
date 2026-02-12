import cv2
import os
import time
import argparse
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ===== CLI =====
parser = argparse.ArgumentParser()
parser.add_argument("--user", required=True)
args = parser.parse_args()

SAVE_DIR = f"dataset/{args.user}"
os.makedirs(SAVE_DIR, exist_ok=True)

# ===== MEDIAPIPE =====
base = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

cap = cv2.VideoCapture(0)
frame_id = 0
counter = 0
last_save = time.time()

print(f"[INFO] Dataset yig‘ilmoqda: {args.user}")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    frame_id += 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(mp.ImageFormat.SRGB, rgb)
    result = detector.detect_for_video(mp_image, frame_id)

    if result.face_landmarks and time.time() - last_save > 1:
        landmarks = result.face_landmarks[0]

        for eye, name in [(LEFT_IRIS, "left"), (RIGHT_IRIS, "right")]:
            xs = [int(landmarks[i].x * w) for i in eye]
            ys = [int(landmarks[i].y * h) for i in eye]

            x1, x2 = max(0, min(xs)-10), min(w, max(xs)+10)
            y1, y2 = max(0, min(ys)-10), min(h, max(ys)+10)

            iris = frame[y1:y2, x1:x2]
            if iris.size == 0:
                continue

            iris = cv2.cvtColor(iris, cv2.COLOR_BGR2GRAY)
            iris = cv2.resize(iris, (64, 64))

            counter += 1
            filename = f"{SAVE_DIR}/{name}_{counter:03d}.png"
            cv2.imwrite(filename, iris)
            print("[SAVED]", filename)

        last_save = time.time()

    cv2.imshow("Collect Iris (2 eyes)", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
