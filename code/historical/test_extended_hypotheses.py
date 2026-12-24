"""Analyze additional feature families and check sensitivity across extractors."""
import argparse
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

from test_hypotheses import SCALES, adjust, confirmatory, dunn, exploratory, group_data, omnibus

AGE_BANDS = ("0–2", "3–9", "10–19", "20–29", "30–39", "40–49", "50–59", "60–69", "70+")


def registered_features(frame):
    people = frame[frame.pose_person_count.gt(0)]
    hands = frame[frame.hand_detected_count.gt(0)]
    frame["ff_age_rank"] = frame.ff_age.map({label: i for i, label in enumerate(AGE_BANDS)})
    ocr = []
    if "tess_text" in frame:
        frame["tess_area_given_text"] = frame.tess_area.where(frame.tess_text.eq(1))
        ocr = [("H8", frame, "group", "tess_text"), ("H8", frame, "continuous", "tess_area_given_text")]
    frame["hse_group"] = frame.hse_label.where(frame.hse_label.isna() |
        frame.hse_label.map(frame.hse_label.value_counts()).ge(5), "rare_expression")
    return [
        ("H6", frame, "group", "hse_group"),
        *[("H6", frame, "continuous", c) for c in frame if c.startswith("hse_") and c not in {"hse_label", "hse_group"}],
        ("H7", frame, "continuous", "ff_age_rank"), ("H7", frame, "group", "ff_gender"),
        *[("H11", people, "group", c) for c in ["pose_torso", "pose_wrist_detected", "wrist_above_shoulder"]],
        *[("H11", people, "continuous", c) for c in ["pose_visible_wrists", "torso_extent", "nose_offset",
                                                   "hand_detected_count"]],
        ("H11", hands, "continuous", "hand_spread"),
        *[("H12", frame, "continuous", c) for c in ["person_area", "person_center_x", "person_center_y",
             "person_center_distance", "face_area", "face_center_distance", "large_objects", "small_objects", "aspect_ratio"]],
        *ocr,
        ("H9", frame, "continuous", "dark_fraction"), ("H9", frame, "continuous", "bright_fraction"),
        *[("H13", frame, "continuous", c) for c in ["yunet_faces", "nano_people", "nano_animals", "nano_classes"]],
    ]


def feature_tests(frame, descriptions):
    for family, data, kind, feature in registered_features(frame):
        for scale in SCALES:
            valid = data[[feature, scale]].dropna()
            row = dict(hypothesis=family, feature=feature, scale=scale, n=len(valid))
            if kind == "continuous":
                if len(valid) < 5 or valid.nunique().min() < 2:
                    yield dict(row, test="Spearman", effect=np.nan, statistic=np.nan, p=np.nan)
                    continue
                rho, p = stats.spearmanr(valid[feature], valid[scale])
                yield dict(row, test="Spearman", effect=rho, statistic=rho, p=p)
            else:
                groups = group_data(data, feature, scale)
                if len(groups) < 2 or min(map(len, groups.values())) < 5:
                    yield dict(row, test="Kruskal-Wallis", effect=np.nan, statistic=np.nan, p=np.nan)
                    continue
                h, p, effect = omnibus(groups)
                for group, values in groups.items():
                    q1, median, q3 = np.quantile(values, [.25, .5, .75])
                    descriptions.append(dict(hypothesis=family, feature=feature, scale=scale,
                                             group=group, n=len(values), q1=q1, median=median, q3=q3))
                yield dict(row, test="Kruskal-Wallis", effect=effect, statistic=h, p=p)


def combo_followup(frame, omnibus_table):
    sets = np.select(
        [frame.persons_count.gt(0) & frame.animals_count.gt(0), frame.persons_count.gt(0), frame.animals_count.gt(0)],
        ["both", "person_only", "animal_only"], default="neither")
    frame = frame.assign(combo=sets)
    results = []
    for scale in SCALES:
        groups = group_data(frame, "combo", scale)
        omnibus_ok = bool(omnibus_table.loc[
            (omnibus_table.feature == "person_animal") & (omnibus_table.scale == scale), "significant"].iloc[0])
        for a,b,z,p in dunn(groups):
            results.append(dict(scale=scale, group_a=a, group_b=b, z=z, p=p, omnibus_significant=omnibus_ok))
    pairs = pd.DataFrame(results)
    pairs["p_holm_30"] = adjust(pairs.p, "holm")
    pairs["significant"] = pairs.omnibus_significant & pairs.p_holm_30.lt(.05)
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "features", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    base = pd.read_csv(args.base, dtype={"id":str})
    additional = pd.read_csv(args.features, dtype={"id":str})
    frame = base.merge(additional, on="id", how="left", indicator=True, validate="one_to_one")
    if len(additional) != len(base) or not frame._merge.eq("both").all() or frame.id.isna().any():
        raise ValueError("Participant ID mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    confirmatory(frame, args.output)
    legacy = exploratory(frame, args.output)
    mapping = {"object":"H13", "emotion":"H6", "demographics":"H7", "background_scene":"H10"}
    legacy["hypothesis"] = legacy.block.map(mapping)
    legacy.loc[legacy.feature.eq("person_animal"), "hypothesis"] = "H5"
    text = legacy.block.eq("text_quality")
    legacy.loc[text & legacy.feature.isin(["has_text", "text_area_percent"]), "hypothesis"] = "H8"
    legacy.loc[text & legacy.hypothesis.isna(), "hypothesis"] = "H9"
    descriptions = []
    expanded = pd.concat([legacy.drop(columns=["p_bh", "significant"]), pd.DataFrame(feature_tests(frame, descriptions))],
                         ignore_index=True)
    expanded["block"] = expanded.block.fillna("extension")
    tested = expanded.p.notna()
    expanded["status"] = np.where(tested, "tested", "insufficient data or variation")
    expanded.loc[tested,"p_bh"] = adjust(expanded.loc[tested,"p"], "bh")
    expanded["significant"] = expanded.p_bh.lt(.05)
    expanded.to_csv(args.output / "expanded_exploratory.csv", index=False)
    pd.DataFrame(descriptions).to_csv(args.output / "extended_groups.csv", index=False)
    pairs = combo_followup(frame, expanded)
    pairs.to_csv(args.output / "person_animal_dunn.csv", index=False)
    features = [c for c in frame if c not in ["id","_merge","all_objects"] and c not in SCALES]
    coverage = pd.DataFrame([dict(feature=c,n_available=frame[c].notna().sum(),
                                  n_missing=frame[c].isna().sum(), n_unique=frame[c].nunique()) for c in features])
    coverage.to_csv(args.output / "feature_coverage.csv", index=False)
    print(expanded.groupby("hypothesis").agg(registered=("feature","size"), tests=("p","count"),
                                            discoveries=("significant","sum")).to_string())
    print(expanded.loc[expanded.significant].sort_values("p_bh").to_string(index=False))
    print(pairs.loc[pairs.significant].to_string(index=False))


if __name__ == "__main__":
    main()
