import shutil, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import mediapipe as mp
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

here = Path(__file__).resolve().parent
model = here / "face_landmarker.task"
if not model.exists():
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task", model)

detector = mp.tasks.vision.FaceLandmarker.create_from_options(
    mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model))))

attrs = pd.read_csv(here / "men_attributes.csv", index_col="filename")
attrs = attrs[attrs["Wearing_Hat"] == -1]

rows = []
for i, name in enumerate(attrs.index):
    if i % 500 == 0:
        print(i, "of", len(attrs))
    img = mp.Image.create_from_file(str(here / "men_images" / name))
    result = detector.detect(img)
    if not result.face_landmarks:
        continue
    p = np.array([(q.x * img.width, q.y * img.height)
                  for q in result.face_landmarks[0]])
    dist = lambda a, b: np.linalg.norm(p[a] - p[b])

    turn = (p[1, 0] - p[234, 0]) / (p[454, 0] - p[234, 0])
    if not 0.43 < turn < 0.57:   # skip side-facing photos
        continue

    width = dist(234, 454)
    rows.append({"filename": name,
                 "length_ratio": dist(10, 152) / width,
                 "forehead_ratio": dist(103, 332) / width,
                 "jaw_ratio": dist(172, 397) / width})

faces = pd.DataFrame(rows).set_index("filename")
faces.to_csv(here / "face_measurements.csv")

hair = ["Bald", "Receding_Hairline", "Straight_Hair", "Wavy_Hair"]
X = StandardScaler().fit_transform(faces.join(attrs[hair]))
km = KMeans(n_clusters=30, n_init=10, random_state=42).fit(X)

out = here / "picked_faces"
out.mkdir(exist_ok=True)
for k in range(30):
    idx = np.where(km.labels_ == k)[0]
    best = idx[np.argmin(np.linalg.norm(X[idx] - km.cluster_centers_[k], axis=1))]
    shutil.copy(here / "men_images" / faces.index[best], out)

print("Done. Check the picked_faces folder.")