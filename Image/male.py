import shutil
from pathlib import Path
import pandas as pd

here = Path(__file__).resolve().parent
base = here / "CelebAMask-HQ"
img_dir = base / "CelebA-HQ-img"
attr_file = base / "CelebAMask-HQ-attribute-anno.txt"

out_dir = here / "men_images"
out_dir.mkdir(exist_ok=True)

df = pd.read_csv(attr_file, sep=r"\s+", skiprows=1)
men = df[df["Male"] == 1]

for name in men.index:
    shutil.copy(img_dir / name, out_dir / name)

men.to_csv(here / "men_attributes.csv", index_label="filename")
print(len(men), "male images copied")