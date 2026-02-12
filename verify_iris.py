import cv2
import argparse
import numpy as np
from numpy.linalg import norm
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

parser = argparse.ArgumentParser()
parser.add_argument("--user", required=True)
args = parser.parse_args()

TEMPLATE = np.load(f"templates/{args.user}.npy")


def cosine(a, b):
    return np.dot(a, b) / (norm(a)*norm(b) + 1e-8)


def gabor(img):
    feats = []
    for theta in [0, np.pi/4, np.pi/2]:
        kernel = cv2.getGaborKernel((21, 21), 5, theta, 10, 0.5)
        f = cv2.filter2D(img, cv2.CV_32F, kernel)
        feats += [f.mean(), f.var()]
    return np.array(feats)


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
TH = 0.85

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    frame_id += 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(mp.ImageFormat.SRGB, rgb)
    res = detector.detect_for_video(mp_img, frame_id)

    status = "NO FACE"
    color = (0, 0, 255)

    if res.face_landmarks:
        feats = []
        for eye in [LEFT_IRIS, RIGHT_IRIS]:
            lm = res.face_landmarks[0]
            xs = [int(lm[i].x*w) for i in eye]
            ys = [int(lm[i].y*h) for i in eye]
            iris = frame[min(ys):max(ys), min(xs):max(xs)]
            if iris.size == 0:
                continue
            iris = cv2.resize(cv2.cvtColor(iris, 0), (64, 64))/255.0
            feats.append(gabor(iris))

        if len(feats) == 2:
            feat = np.concatenate(feats)
            score = cosine(feat, TEMPLATE)
            if score > TH:
                status = f"{args.user.upper()} ({score:.2f})"
                color = (0, 255, 0)
            else:
                status = f"BEGONA ({score:.2f})"

    cv2.putText(frame, status, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Iris Verification (2 eyes)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
