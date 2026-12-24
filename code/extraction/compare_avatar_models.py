"""Summarize paired extractor comparison without publishing per-avatar outputs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

AGE = ("0–2", "3–9", "10–19", "20–29", "30–39", "40–49", "50–59", "60–69", "70+")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "predictions", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    base = pd.read_csv(args.base, dtype={"id": str})
    raw = pd.read_csv(args.predictions, dtype={"id": str})
    data = raw.merge(base, on="id", validate="one_to_one")
    manual = data.merge(pd.read_csv(args.reference, dtype={"id": str}), on="id", validate="one_to_one")
    checks = [
        ("face", "Haar", manual.faces_count.gt(0)), ("face", "YuNet", manual.yunet_faces.gt(0)),
        ("torso", "YOLOv8n-pose", manual.pose_n_pose_torso.fillna(0).eq(1)),
        ("torso", "YOLOv8s-pose", manual.pose_s_pose_torso.fillna(0).eq(1)),
        ("wrist", "YOLOv8n-pose", manual.pose_n_pose_wrist_detected.fillna(0).eq(1)),
        ("wrist", "YOLOv8s-pose", manual.pose_s_pose_wrist_detected.fillna(0).eq(1)),
        ("text", "EasyOCR", manual.has_text.eq(1)), ("text", "Tesseract 5", manual.tess_text.eq(1)),
        ("outdoor", "Places365", manual.scene_outdoor_score.ge(.5)),
    ]
    reference = []
    correctness = {}
    for task, model, pred in checks:
        allowed = manual[task].notna()
        truth = manual.loc[allowed, task].eq(1)
        pred = pred[allowed]
        correctness.setdefault(task, []).append((model, (pred == truth).to_numpy()))
        tp = int((truth & pred).sum())
        fp = int((~truth & pred).sum())
        fn = int((truth & ~pred).sum())
        tn = int((~truth & ~pred).sum())
        reference.append(dict(task=task, model=model, n=tp+fp+fn+tn, tp=tp, fp=fp, fn=fn, tn=tn,
                              f1=2*tp/(2*tp+fp+fn), balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2))
    predictions = []
    for name, a, b in [
        ("face_count", "faces_count", "yunet_faces"),
        ("people_count", "persons_count", "nano_people"),
        ("animals_count", "animals_count", "nano_animals"),
        ("object_classes", "unique_classes", "nano_classes"),
        ("pose_count", "pose_n_pose_person_count", "pose_s_pose_person_count"),
        ("expression", "hse_label", "fer_label"), ("expression_cached", "hse_label", "dominant_emotion"),
        ("estimated_gender", "ff_gender", "gender"), ("text_present", "has_text", "tess_text"),
    ]:
        eligible = data[[a, b]].dropna()
        if name == "estimated_gender":
            eligible = eligible[eligible[b].ne("NoFace")]
        if name == "expression_cached":
            eligible = eligible.loc[data.faces_count.gt(0)]
        predictions.append(dict(task=name, original=a, alternative=b, n=len(eligible), agreement=(eligible[a]==eligible[b]).mean(),
                                mean_absolute_difference=(eligible[a]-eligible[b]).abs().mean() if name.endswith("count") or name=="object_classes" else np.nan))
    age = data[["ff_age", "age"]].dropna()
    bands = pd.cut(age.age, [-np.inf, 2, 9, 19, 29, 39, 49, 59, 69, np.inf], labels=AGE)
    predictions.append(dict(task="estimated_age_band", original="ff_age", alternative="insightface_age_band",
                            n=len(age), agreement=(age.ff_age == bands.astype("string")).mean(),
                            mean_absolute_difference=np.nan))
    coverage = []
    for name, columns in [
        ("Haar", ("faces_count",)), ("YuNet", ("yunet_faces", "yunet_ms")),
        ("YOLOv8n-pose", ("pose_n_pose_person_count", "pose_n_ms")),
        ("YOLOv8s-pose", ("pose_s_pose_person_count", "pose_s_ms")),
        ("EasyOCR", ("has_text",)), ("Tesseract 5", ("tess_text",)),
    ]:
        coverage.append(dict(model=name, n=len(data), positive=int(data[columns[0]].gt(0).sum()),
                             median_ms=data[columns[1]].median() if len(columns) == 2 else np.nan))
    args.output.mkdir(parents=True, exist_ok=True)
    paired = []
    for task, variants in correctness.items():
        if len(variants) != 2:
            continue
        (name_a, first), (name_b, second) = variants
        first_only = int((first & ~second).sum())
        second_only = int((~first & second).sum())
        discordant = first_only + second_only
        p = stats.binomtest(first_only, discordant, .5).pvalue if discordant else 1.0
        paired.append(dict(task=task, model_a=name_a, model_b=name_b, n=len(first),
                           a_correct_only=first_only, b_correct_only=second_only, p_exact=p))
    pd.DataFrame(paired).to_csv(args.output / "manual_paired.csv", index=False)
    pd.DataFrame(reference).to_csv(args.output / "manual_evaluation.csv", index=False)
    pd.DataFrame(predictions).to_csv(args.output / "extractor_agreement.csv", index=False)
    pd.DataFrame(coverage).to_csv(args.output / "extractor_coverage.csv", index=False)
    print(pd.DataFrame(reference).to_string(index=False))
    print(pd.DataFrame(predictions).to_string(index=False))
    print(pd.DataFrame(coverage).to_string(index=False))


if __name__ == "__main__":
    main()
