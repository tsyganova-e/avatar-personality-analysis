"""Paired model benchmark and extraction of pose, composition, face and text features."""
import argparse
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageOps

MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)
HSE = ("angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise")
FER = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
AGE = ("0–2", "3–9", "10–19", "20–29", "30–39", "40–49", "50–59", "60–69", "70+")
ANCHORS = np.float32([[38.29, 51.70], [73.53, 51.50], [56.03, 71.74], [41.55, 92.37], [70.73, 92.20]])


def load(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run(model, image):
    return model.run(None, {model.get_inputs()[0].name: image.transpose(2, 0, 1)[None].astype("float32")})[0][0]


def softmax(vector):
    exp = np.exp(vector - np.max(vector))
    return exp / exp.sum()


def object_predictions(image, model, keypoints):
    height, width = image.shape[:2]
    scale = 640 / max(height, width)
    size = (round(width * scale), round(height * scale))
    x, y = (640 - size[0]) // 2, (640 - size[1]) // 2
    padded = np.full((640, 640, 3), 114, dtype=np.uint8)
    padded[y:y+size[1], x:x+size[0]] = cv2.resize(image, size)
    scores = run(model, padded.astype("float32") / 255).T
    classes = np.zeros(len(scores), dtype=int) if keypoints else scores[:, 4:].argmax(axis=1)
    confidence = scores[np.arange(len(scores)), 4 + classes]
    selected = confidence >= .25
    scores, confidence, classes = scores[selected], confidence[selected], classes[selected]
    if not len(scores):
        return np.empty((0, 4)), classes, confidence, np.empty((0, 17, 3))
    boxes = scores[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    keep = cv2.dnn.NMSBoxesBatched(boxes.tolist(), confidence.tolist(), classes.tolist(), .25, .45)
    keep = np.asarray(keep, dtype=int).reshape(-1)
    boxes, classes, confidence, scores = boxes[keep], classes[keep], confidence[keep], scores[keep]
    boxes[:, 2:] += boxes[:, :2]
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - x) / (scale * width), 0, 1)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - y) / (scale * height), 0, 1)
    points = scores[:, 5:].reshape(-1, 17, 3).copy() if keypoints else np.empty((0, 17, 3))
    points[..., 0] = (points[..., 0] - x) / (scale * width)
    points[..., 1] = (points[..., 1] - y) / (scale * height)
    return boxes, classes, confidence, points


def summarize_pose(boxes, points):
    if not len(boxes):
        return {"pose_person_count": 0}
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    i = areas.argmax()
    left, top, right, bottom = boxes[i]
    sx, sy = (left + right) / 2, (top + bottom) / 2
    result = dict(pose_person_count=len(boxes), person_area=areas[i], person_center_x=sx,
                  person_center_y=sy, person_center_distance=np.hypot(sx - .5, sy - .5))
    p = points[i]
    visible = (p[:, 2] >= .5) & (p[:, :2] >= 0).all(axis=1) & (p[:, :2] <= 1).all(axis=1)
    shoulders = visible[5] and visible[6]
    hips = visible[[11, 12]].any()
    result.update(pose_torso=int(shoulders and hips), pose_wrist_detected=int(visible[[9, 10]].any()),
                  pose_visible_keypoints=int(visible.sum()), pose_visible_wrists=int(visible[[9, 10]].sum()))
    comparable = visible[[5, 6]] & visible[[9, 10]]
    if comparable.any():
        result["wrist_above_shoulder"] = int((p[[9, 10], 1][comparable] < p[[5, 6], 1][comparable]).any())
    if shoulders and visible[0]:
        width = np.linalg.norm(p[5, :2] - p[6, :2])
        result["nose_offset"] = abs(p[0, 0] - p[[5, 6], 0].mean()) / max(width, .01)
    if shoulders and hips:
        hip_y = p[[11, 12], 1][visible[[11, 12]]].mean()
        result["torso_extent"] = abs(hip_y - p[[5, 6], 1].mean())
    return result


def detect_face(image, detector):
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, rows = detector.detect(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if rows is None:
        return 0, None, {}
    x, y, w, h = rows[np.argmax(rows[:, 2] * rows[:, 3]), :4]
    biggest = rows[np.argmax(rows[:, 2] * rows[:, 3])]
    transform, _ = cv2.estimateAffinePartial2D(biggest[4:14].reshape(5, 2), ANCHORS, method=cv2.LMEDS)
    if transform is None:
        return len(rows), None, {}
    face = cv2.warpAffine(image, transform, (112, 112), borderMode=cv2.BORDER_REPLICATE)
    return len(rows), face, dict(face_area=(w * h) / (width * height),
                                face_center_distance=np.hypot((x+w/2)/width-.5, (y+h/2)/height-.5))


def classify_face(face, models):
    x = cv2.resize(face, (224, 224)).astype("float32") / 255
    normalized = (x - MEAN) / STD
    fer = softmax(run(models["fer"], face.astype("float32") / 127.5 - 1))
    hse = softmax(run(models["hse"], normalized))
    fair = run(models["fairface"], normalized)
    age, sex = softmax(fair[9:18]), softmax(fair[7:9])
    metrics = {f"hse_{name}": float(score) for name, score in zip(HSE, hse)}
    metrics.update(fer_label=FER[fer.argmax()], fer_happy=float(fer[3]), hse_label=HSE[hse.argmax()],
                   ff_age=AGE[age.argmax()], ff_gender=("Male", "Female")[sex.argmax()],
                   ff_age_score=float(age.max()), ff_gender_score=float(sex.max()))
    return metrics


def detect_text(image, tessdata):
    scale = min(3, 960 / max(image.shape[:2]))
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    with NamedTemporaryFile(suffix=".png") as png:
        cv2.imwrite(png.name, gray)
        result = subprocess.run(["tesseract", png.name, "stdout", "--tessdata-dir", str(tessdata),
                                 "-l", "eng+rus", "--psm", "11", "tsv"], capture_output=True, check=True, text=True)
    mask = np.zeros(gray.shape, np.uint8)
    terms = 0
    for line in result.stdout.splitlines()[1:]:
        cells = line.split("\t", 11)
        if len(cells) != 12 or not any(c.isalnum() for c in cells[11]) or float(cells[10]) < 50:
            continue
        x, y, w, h = map(int, cells[6:10])
        mask[y:y+h, x:x+w] = 1
        terms += 1
    return dict(tess_text=int(terms > 0), tess_regions=terms, tess_area=float(mask.mean()))


def read_image(directory, identifier):
    path = directory / f"{identifier}.jpg"
    if not path.exists():
        path = path.with_suffix(".png")
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def extract(args):
    timing = dict()
    models = {k: load(args.models / f"{k}.onnx") for k in ("fer", "hse", "fairface")}
    pose_names = ("pose_n", "pose_s") if args.benchmark else (args.pose,)
    models.update({k: load(args.models / f"{k}.onnx") for k in pose_names})
    yolo = load(args.models / "objects.onnx")
    detector = cv2.FaceDetectorYN.create(str(args.models / "yunet.onnx"), "", (320, 320), .8)
    if not args.benchmark:
        import mediapipe as mp
        hand_options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(args.models / "hand_landmarker.task")),
            num_hands=4, min_hand_detection_confidence=.5, min_hand_presence_confidence=.5)
        hand_model = mp.tasks.vision.HandLandmarker.create_from_options(hand_options)
    cv2.setNumThreads(1)
    ids = pd.read_csv(args.ids, dtype={"id": str}).id
    partial = args.output.with_suffix(".partial.csv")
    features = []
    if args.resume and partial.is_file():
        saved = pd.read_csv(partial, dtype={"id": str}, float_precision="round_trip")
        if saved.id.tolist() != ids.iloc[:len(saved)].tolist():
            raise ValueError(f"{partial}: IDs do not match the requested run")
        features = saved.to_dict("records")
    for i, identifier in enumerate(ids.iloc[len(features):], len(features) + 1):
        rgb = read_image(args.images, identifier)
        row = dict(id=identifier)
        features.append(row)
        t = perf_counter()
        count, face, composition = detect_face(rgb, detector)
        row.update(yunet_faces=count, yunet_ms=(perf_counter()-t)*1000, **composition)
        if face is not None:
            row.update(classify_face(face, models))
        if args.run_ocr or args.ocr_benchmark:
            row.update(detect_text(rgb, args.tessdata))
        for name in pose_names:
            t = perf_counter()
            boxes, _, _, points = object_predictions(rgb, models[name], True)
            pose = summarize_pose(boxes, points)
            if args.benchmark:
                row.update({name + "_" + k: v for k, v in pose.items()})
                row[name + "_ms"] = (perf_counter()-t)*1000
            else:
                row.update(pose)
        boxes, classes, _, _ = object_predictions(rgb, yolo, False)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        row.update(nano_objects=len(boxes), nano_people=int((classes == 0).sum()),
                   nano_animals=int(np.isin(classes, list(range(14, 24))).sum()),
                   nano_classes=len(set(classes)), large_objects=int((area >= .30).sum()),
                   small_objects=int((area < .05).sum()))
        if args.benchmark:
            continue
        hands = hand_model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        row["hand_detected_count"] = len(hands.hand_landmarks)
        if hands.hand_landmarks:
            fingers = np.array([[p.x * rgb.shape[1], p.y * rgb.shape[0]] for p in hands.hand_landmarks[0]])
            palm = np.linalg.norm(fingers[0] - fingers[9])
            row["hand_spread"] = np.linalg.norm(fingers[4] - fingers[20]) / max(palm, 1)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        row.update(dark_fraction=float((gray <= 5).mean()), bright_fraction=float((gray >= 250).mean()),
                   aspect_ratio=gray.shape[1]/gray.shape[0])
        if i % 100 == 0:
            temporary = partial.with_suffix(".tmp")
            pd.DataFrame(features).to_csv(temporary, index=False)
            temporary.replace(partial)
            print(f"{i}/{len(ids)}", flush=True)
    table = pd.DataFrame(features)
    table.to_csv(args.output, index=False)
    if not args.benchmark:
        hand_model.close()
    print(f"{len(table)} rows -> {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "images", "tessdata", "ids", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--ocr-benchmark", action="store_true")
    parser.add_argument("--run-ocr", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue the same extraction from its checkpoint")
    parser.add_argument("--pose", choices=["pose_n", "pose_s"], default="pose_n")
    extract(parser.parse_args())
