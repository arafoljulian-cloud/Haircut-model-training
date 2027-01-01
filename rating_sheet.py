from pathlib import Path
import pandas as pd

here = Path(__file__).resolve().parent
faces = sorted(p.name for p in (here / "picked_faces").glob("*.jpg"))
cuts = ["Buzz cut", "Crew cut", "French crop", "Side part",
        "Quiff", "Pompadour", "Slick back", "Textured fringe"]

rows = [{"photo": f, "haircut": c, "rating_1_to_5": "", "comment": ""}
        for f in faces for c in cuts]

pd.DataFrame(rows).to_csv(here / "rating_sheet.csv", index=False)
print(len(faces), "faces,", len(rows), "rows")