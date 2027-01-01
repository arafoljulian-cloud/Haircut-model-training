from pathlib import Path
import pandas as pd, torch
from PIL import Image
from torch import nn
from torchvision import models, transforms as T

HERE = Path(__file__).resolve().parent / "Image"
LABELS = ["Bald", "Receding_Hairline", "Straight_Hair", "Wavy_Hair", "Bangs"]
device = "cuda" if torch.cuda.is_available() else "cpu"

def build(name):
    m = getattr(models, name)(weights=None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(LABELS))
    return m.to(device)
import numpy as np, mediapipe as mp
from PIL import ImageOps

detector = mp.tasks.vision.FaceLandmarker.create_from_options(
    mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(
        model_asset_path=str(HERE / "face_landmarker.task"))))
ref = pd.read_csv(HERE / "face_measurements.csv")
low, high = ref.quantile(0.3, numeric_only=True), ref.quantile(0.7, numeric_only=True)

model = build("efficientnet_b0")
model.load_state_dict(torch.load(HERE / "efficientnet_b0_big.pt"))
model.eval()
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

cuts = {"Oval": ["Quiff", "Side part", "Crew cut"],
        "Round": ["Pompadour", "Quiff", "Side part"],
        "Square": ["Crew cut", "Slick back", "Side part"],
        "Oblong": ["French crop", "Textured fringe", "Side part"],
        "Heart": ["Textured fringe", "Side part", "Slick back"],
        "Diamond": ["Textured fringe", "French crop", "Side part"]}

barber = {  # sides, top
    "Quiff": ("taper, guard 3", "4 in front, 2-3 in back, brushed up"),
    "Side part": ("taper, guard 3", "3 in, combed to one side"),
    "Crew cut": ("taper, guard 2", "1 in, slightly longer in front"),
    "Pompadour": ("fade, guard 1-2", "5 in front, swept up and back"),
    "Slick back": ("undercut, guard 3", "5 in, combed back"),
    "French crop": ("fade, guard 1-2", "1.5 in, short straight fringe"),
    "Textured fringe": ("fade, guard 2", "3 in, textured, pushed forward"),
    "Buzz cut": ("guard 2", "guard 3")}

def recommend(path):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(img)))
    if not res.face_landmarks:
        return print("No face found.")
    p = np.array([(q.x * img.width, q.y * img.height) for q in res.face_landmarks[0]])
    d = lambda a, b: np.linalg.norm(p[a] - p[b])
    w = d(234, 454)
    length, fore, jaw = d(10, 152) / w, d(103, 332) / w, d(172, 397) / w

    if length > high["length_ratio"]: shape = "Oblong"
    elif jaw > high["jaw_ratio"]: shape = "Square"
    elif length < low["length_ratio"]: shape = "Round"
    elif fore > high["forehead_ratio"] and jaw < low["jaw_ratio"]: shape = "Heart"
    elif fore < low["forehead_ratio"] and jaw < low["jaw_ratio"]: shape = "Diamond"
    else: shape = "Oval"

    cx, cy = p.mean(axis=0)
    s, cy = 1.1 * w, cy - 0.15 * w   # head crop similar to training photos
    crop = img.crop((int(cx - s), int(cy - s), int(cx + s), int(cy + s)))
    with torch.no_grad():
        out = model(tf(crop).unsqueeze(0).to(device))[0]
    found = [l for l, v in zip(LABELS, out) if v > 0]

    upkeep = {"Buzz cut": 1, "Crew cut": 1, "French crop": 2, "Side part": 2,
              "Textured fringe": 2, "Quiff": 3, "Pompadour": 3, "Slick back": 3}
    most = int(input("Styling effort you want (1 low, 2 medium, 3 high): "))

    print("Face shape:", shape, "| Hair:", found or "none detected")
    if "Bald" in found:
        return print("Looks bald: suggest scalp and beard grooming.")

    ranked = []
    for c, level in upkeep.items():
        score, why = 0, []
        if c in cuts[shape]:
            score += 3 - cuts[shape].index(c) * 0.5
            why.append(f"suits a {shape.lower()} face")
        if level <= most:
            score += 1
            why.append("fits your styling effort")
        else:
            score -= 2
        if "Receding_Hairline" in found and c in ["French crop", "Crew cut", "Buzz cut"]:
            score += 2
            why.append("works with a receding hairline")
        if "Bangs" in found and c in ["French crop", "Textured fringe"]:
            score += 0.5
            why.append("uses your current fringe")
        ranked.append((score, c, why))

    for score, c, why in sorted(ranked, reverse=True)[:3]:
        print(f"\n{c}: {', '.join(why)}\n  Sides: {barber[c][0]}\n  Top: {barber[c][1]}")

recommend(HERE / "test.jpg")