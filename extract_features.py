import cv2
import os
import argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--user", required=True)
args = parser.parse_args()

DATASET = f"dataset/{args.user}"
TEMPLATE_DIR = "templates"
os.makedirs(TEMPLATE_DIR, exist_ok=True)


def gabor(img):
    feats = []
    for theta in [0, np.pi/4, np.pi/2]:
        kernel = cv2.getGaborKernel((21, 21), 5, theta, 10, 0.5)
        f = cv2.filter2D(img, cv2.CV_32F, kernel)
        feats += [f.mean(), f.var()]
    return np.array(feats)  # 6 ta feature


left_feats = []
right_feats = []

for file in sorted(os.listdir(DATASET)):
    path = os.path.join(DATASET, file)
    img = cv2.imread(path, 0)
    if img is None:
        continue

    img = img / 255.0

    if file.startswith("left_"):
        left_feats.append(gabor(img))
    elif file.startswith("right_"):
        right_feats.append(gabor(img))

# ===== MUHIM: CHAP + O‘NG BIRLASHTIRILADI =====
left_mean = np.mean(left_feats, axis=0)
right_mean = np.mean(right_feats, axis=0)

template = np.concatenate([left_mean, right_mean])  # 12 o‘lcham

np.save(f"{TEMPLATE_DIR}/{args.user}.npy", template)

print(f"✅ 2-ko‘zli template yaratildi: {args.user}")
print("Template shape:", template.shape)
