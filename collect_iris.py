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
parser.add_argument("--max", type=int, default=50)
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
left_counter = 0
right_counter = 0

left_last_save = time.time()
right_last_save = time.time()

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

        for eye, eye_name, color in [
            (LEFT_IRIS, "left", (0, 255, 0)),
            (RIGHT_IRIS, "right", (255, 0, 0))
        ]:

            xs = [int(landmarks[i].x * w) for i in eye]
            ys = [int(landmarks[i].y * h) for i in eye]

            pad = 15
            x1 = max(0, min(xs) - pad)
            x2 = min(w, max(xs) + pad)
            y1 = max(0, min(ys) - pad)
            y2 = min(h, max(ys) + pad)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            iris_crop = frame[y1:y2, x1:x2]

            # ===== LEFT =====
            if eye_name == "left":
                if time.time() - left_last_save > 1 and left_counter < args.max:
                    filename = f"{SAVE_DIR}/left_{left_counter}.png"
                    cv2.imwrite(filename, iris_crop)
                    print(f"[SAVED] {filename}")
                    left_counter += 1
                    left_last_save = time.time()

            # ===== RIGHT =====
            if eye_name == "right":
                if time.time() - right_last_save > 1 and right_counter < args.max:
                    filename = f"{SAVE_DIR}/right_{right_counter}.png"
                    cv2.imwrite(filename, iris_crop)
                    print(f"[SAVED] {filename}")
                    right_counter += 1
                    right_last_save = time.time()

    cv2.putText(frame,
                f"L:{left_counter}/{args.max}  R:{right_counter}/{args.max}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2)

    cv2.imshow("Collect Iris Dataset", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

    if left_counter >= args.max and right_counter >= args.max:
        print("[INFO] Dataset yig‘ish tugadi.")
        break

cap.release()
cv2.destroyAllWindows()
