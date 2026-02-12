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

    if result.face_landmarks:
        landmarks = result.face_landmarks[0]

        for eye, color in [(LEFT_IRIS, (0, 255, 0)), (RIGHT_IRIS, (255, 0, 0))]:
            xs = [int(landmarks[i].x * w) for i in eye]
            ys = [int(landmarks[i].y * h) for i in eye]

            # Iris markazi
            cx = int(sum(xs) / len(xs))
            cy = int(sum(ys) / len(ys))

            # Radius
            radius = int(max(
                [((xs[i]-cx)**2 + (ys[i]-cy)**2)**0.5 for i in range(len(xs))]
            ))

            # 🔵 Doira chizish
            cv2.circle(frame, (cx, cy), radius, color, 2)

            # 🟩 Bounding box
            x1, x2 = max(0, min(xs)-10), min(w, max(xs)+10)
            y1, y2 = max(0, min(ys)-10), min(h, max(ys)+10)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    color = (0, 0, 255)
    cv2.putText(frame, "Dataset yig'ilmoqda...", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Collect Iris (2 eyes)", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
