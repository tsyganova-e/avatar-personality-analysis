"""Extract scene and estimated background features, then join existing features."""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageOps

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SCALES = [f"BF{i}" for i in range(1, 6)]
DATA_DIR = Path(__file__).resolve().parents[2] / "data/private"


def read_table(path):
    frame = pd.read_csv(path, dtype={"id": str})
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError(f"{path}: missing or duplicate id")
    return frame


def join_exact(left, right, source):
    if set(left["id"]) != set(right["id"]):
        raise ValueError(f"{source}: participant IDs do not match")
    overlap = left.columns.intersection(right.columns).difference(["id"])
    if len(overlap):
        raise ValueError(f"{source}: overlapping columns {list(overlap)}")
    return left.merge(right, on="id", validate="one_to_one")


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def infer(model, pixels):
    tensor = ((pixels - MEAN) / STD).transpose(2, 0, 1)[None]
    return model.run([model.get_outputs()[0].name], {model.get_inputs()[0].name: tensor})[0]


def extract(image, scene, foreground, labels, outdoor):
    scene_image = ImageOps.fit(image, (224, 224), method=Image.Resampling.BILINEAR)
    logits = infer(scene, np.asarray(scene_image, dtype=np.float32) / 255)[0]
    scores = np.exp(logits - logits.max())
    scores /= scores.sum()
    best = int(scores.argmax())

    resized = image.resize((320, 320), Image.Resampling.LANCZOS)
    rgb = np.asarray(resized, dtype=np.float32)
    mask_scores = infer(foreground, rgb / max(float(rgb.max()), 1.0))[0, 0]
    if not (np.isfinite(logits).all() and np.isfinite(mask_scores).all()):
        raise ValueError("Model produced non-finite scores")
    background_mask = mask_scores < 0.5
    features = {
        "scene_label": labels[best][3:],
        "scene_top_score": float(scores[best]),
        "scene_outdoor_score": float(scores[outdoor].sum()),
        "background_fraction": float(background_mask.mean()),
    }
    # Exclude tiny background regions from the color summaries.
    if background_mask.sum() >= 0.01 * background_mask.size:
        hsv = np.asarray(resized.convert("HSV"))
        pixels = hsv[background_mask]
        features.update(
            background_brightness_mean=float(pixels[:, 2].mean() / 255),
            background_brightness_sd=float(pixels[:, 2].std() / 255),
            background_saturation_mean=float(pixels[:, 1].mean() / 255),
        )
    else:
        features.update(
            background_brightness_mean=np.nan,
            background_brightness_sd=np.nan,
            background_saturation_mean=np.nan,
        )
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    data = args.data_dir
    models = args.model_dir

    combined = read_table(data / "avatar_object_features.csv")
    scores = read_table(data / "st-data-bf-anon.csv")[["id", *SCALES]]
    reference = join_exact(combined.drop(columns=SCALES), scores, "5PFQ")
    if not combined[SCALES].equals(reference[SCALES]):
        raise ValueError("Object table contains scores different from 5PFQ source")
    for filename in ("emotions_features.csv", "demographics_features.csv", "text_quality_features.csv"):
        combined = join_exact(combined, read_table(data / filename), filename)

    categories = [line.split() for line in (models / "categories_places365.txt").read_text().splitlines()]
    labels = [label for label, _ in sorted(categories, key=lambda row: int(row[1]))]
    environments = dict(line.split() for line in (models / "IO_places365.txt").read_text().splitlines())
    if len(labels) != 365 or set(labels) != set(environments) or set(environments.values()) != {"1", "2"}:
        raise ValueError("Invalid Places365 category files")
    outdoor = np.array([environments[label] == "2" for label in labels])
    scene = session(models / "places365.onnx")
    foreground = session(models / "u2netp.onnx")

    images = data / "BF_photo"
    rows = []
    for user_id in combined["id"]:
        path = images / f"{user_id}.jpg"
        if not path.is_file():
            path = images / f"{user_id}.png"
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            rows.append({"id": user_id, **extract(image, scene, foreground, labels, outdoor)})
        if len(rows) % 100 == 0:
            print(f"Processed {len(rows)}/{len(combined)} avatars", flush=True)

    background = pd.DataFrame(rows)
    combined = join_exact(combined, background, "background/scene")
    background.to_csv(data / "background_features.csv", index=False)
    combined.to_csv(data / "avatar_features_all.csv", index=False)
    print(f"Saved {len(combined)} rows and {len(combined.columns)} columns")


if __name__ == "__main__":
    main()
