"""Extract baseline Haar/YOLO counts from authorized, locally held images."""
import argparse
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

SCALES = [f"BF{i}" for i in range(1, 6)]
ANIMALS = set("bird cat dog horse sheep cow elephant bear zebra giraffe".split())


def extract(scores, images, weights, output):
    if output.exists():
        raise FileExistsError("Choose a new output file; existing features are preserved.")
    if not weights.is_file():
        raise FileNotFoundError("Local YOLOv8m weights are required.")
    data = pd.read_csv(scores, dtype={"id": str})
    if not {"id", *SCALES}.issubset(data.columns):
        raise ValueError("Missing id or BF1–BF5 columns.")
    if data.id.isna().any() or data.id.duplicated().any():
        raise ValueError("Missing or repeated photograph ID.")
    paths = {}
    for path in images.iterdir():
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.stem in paths:
                raise ValueError("More than one image for a photograph ID.")
            paths[path.stem] = path
    if not set(data.id).issubset(paths):
        raise ValueError("Some photographs are missing.")
    detector = YOLO(str(weights))
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        raise RuntimeError("Haar cascade was not loaded.")
    rows = []
    for _, row in data.iterrows():
        image = cv2.imread(str(paths[row.id]))
        if image is None:
            raise ValueError("An image could not be decoded; no partial output was written.")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        result = detector(image, conf=.25, verbose=False)[0]
        boxes = [(detector.names[int(box.cls[0])], float(box.conf[0])) for box in result.boxes]
        labels = [name for name, _ in boxes]
        rows.append({"id": row.id, **{s: row[s] for s in SCALES},
                     "faces_count": len(faces), "persons_count": labels.count("person"),
                     "animals_count": sum(name in ANIMALS for name in labels),
                     "unique_classes": len(set(labels)),
                     "all_objects": [f"{name} ({score:.6f})" for name, score in boxes]})
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False, mode="x")
    print(f"Processed {len(rows)} photographs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "images", "weights", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    extract(args.scores, args.images, args.weights, args.output)
