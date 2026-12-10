"""Reproduce the four report hypotheses and scan additional avatar features."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SCALES = [f"BF{i}" for i in range(1, 6)]
HYPOTHESES = dict(H1="faces_count", H2="persons_count", H3="animals_count", H4="unique_classes")


def adjust(p, method):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    result = np.empty_like(p)
    if method == "holm":
        result[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    else:
        result = stats.false_discovery_control(p, method="bh")
    return result


def group_data(frame, group, scale):
    return {str(key): rows[scale].to_numpy() for key, rows in frame[[group, scale]].dropna().groupby(group, sort=True)}


def omnibus(groups):
    values = list(groups.values())
    n = sum(map(len, values))
    k = len(values)
    h, p = stats.kruskal(*values)
    effect = max(0, (h - k + 1) / (n - k))
    return h, p, effect


def bootstrap_effect(groups, rng, samples=2000):
    # Resample within groups, preserving their original sizes.
    vectors = list(groups.values())
    draws = [rng.choice(values, size=(samples, len(values))) for values in vectors]
    statistic = stats.kruskal(*draws, axis=1).statistic
    n, k = sum(map(len, vectors)), len(vectors)
    effects = np.maximum(0, (statistic - k + 1) / (n - k))
    return np.quantile(effects, [.025, .975])


def dunn(groups):
    values = np.concatenate(list(groups.values()))
    ranks = stats.rankdata(values)
    n = len(values)
    _, ties = np.unique(values, return_counts=True)
    variance = n * (n + 1) / 12 - np.sum(ties**3 - ties) / (12 * (n - 1))
    by_group = dict(zip(groups, np.split(ranks, np.cumsum([len(x) for x in groups.values()])[:-1])))
    for (a, x), (b, y) in combinations(by_group.items(), 2):
        z = (x.mean() - y.mean()) / np.sqrt(variance * (1 / len(x) + 1 / len(y)))
        yield a, b, z, 2 * stats.norm.sf(abs(z))


def confirmatory(frame, output):
    tests, pairs, descriptions = [], [], []
    rng = np.random.default_rng(2026)
    for hypothesis, feature in HYPOTHESES.items():
        subset = frame.assign(group=pd.cut(frame[feature], [-1, 0, 1, np.inf], labels=["0", "1", "2+"]).astype("string"))
        for scale in SCALES:
            groups = group_data(subset, "group", scale)
            if set(groups) != {"0", "1", "2+"} or min(map(len, groups.values())) < 5:
                raise ValueError(f"{hypothesis}/{scale}: expected all three groups with at least five observations")
            h, p, effect = omnibus(groups)
            record = {"hypothesis": hypothesis, "feature": feature, "scale": scale}
            ci_low, ci_high = bootstrap_effect(groups, rng)
            tests.append(dict(record, n=sum(map(len, groups.values())), H=h, p=p, eta2_H=effect,
                              eta2_ci_low=ci_low, eta2_ci_high=ci_high))
            for group, values in groups.items():
                q1, median, q3 = np.quantile(values, [.25, .5, .75])
                descriptions.append(dict(record, group=group, n=len(values), q1=q1, median=median, q3=q3))
            for a, b, z, p_pair in dunn(groups):
                pairs.append(dict(record, group_a=a, group_b=b, z=z, p=p_pair))
    tests, pairs, descriptions = map(pd.DataFrame, (tests, pairs, descriptions))
    tests["p_holm_20"] = adjust(tests.p, "holm")
    tests["significant"] = tests.p_holm_20 < .05
    pairs["p_holm_60"] = adjust(pairs.p, "holm")
    pairs = pairs.merge(tests[["hypothesis", "scale", "significant"]].rename(columns={"significant": "omnibus_significant"}),
                        on=["hypothesis", "scale"], validate="many_to_one")
    pairs["significant"] = pairs.omnibus_significant & pairs.p_holm_60.lt(.05)
    for hypothesis in HYPOTHESES:
        folder = output / hypothesis
        folder.mkdir(exist_ok=True)
        for name, table in (("omnibus", tests), ("dunn", pairs), ("group_summary", descriptions)):
            table.loc[table.hypothesis.eq(hypothesis)].to_csv(folder / f"{name}.csv", index=False)
    tests.to_csv(output / "primary_summary.csv", index=False)
    return tests


def exploratory(frame, output):
    rows, descriptions = [], []
    detected = frame[frame.faces_count.gt(0)]
    demographics = frame[frame.gender.isin(["Male", "Female"])]
    text = frame[frame.has_text.eq(1)]
    continuous = [
        ("object", frame, list(HYPOTHESES.values())),
        ("emotion", detected, [c for c in frame if c.startswith("emotion_")]),
        ("demographics", demographics, ["age"]),
        ("text_quality", frame, ["sharpness", "contrast", "brightness"]),
        ("text_quality", text, ["text_area_percent"]),
        ("background_scene", frame, ["scene_outdoor_score", "background_fraction", "background_brightness_mean",
                                    "background_brightness_sd", "background_saturation_mean"]),
    ]
    for block, data, features in continuous:
        for feature in features:
            for scale in SCALES:
                valid = data[[feature, scale]].dropna()
                if len(valid) < 5 or valid.nunique().min() < 2:
                    continue
                rho, p = stats.spearmanr(valid[feature], valid[scale])
                rows.append(dict(block=block, feature=feature, scale=scale, n=len(valid),
                                 test="Spearman", statistic=rho, effect=rho, p=p))

    combo = frame.assign(person_animal=np.select(
        [frame.persons_count.gt(0) & frame.animals_count.gt(0), frame.persons_count.gt(0), frame.animals_count.gt(0)],
        ["both", "person_only", "animal_only"], default="neither"))
    scene_counts = frame.scene_label.value_counts()
    scenes = frame.assign(scene_group=frame.scene_label.where(frame.scene_label.isna() | frame.scene_label.map(scene_counts).ge(20), "rare_scene"))
    emotion_counts = detected.dominant_emotion.value_counts()
    emotions = detected.assign(emotion_group=detected.dominant_emotion.where(
        detected.dominant_emotion.isna() | detected.dominant_emotion.map(emotion_counts).ge(5), "rare_emotion"))
    smiling = detected.assign(smile_proxy=detected.emotion_happy.gt(40).where(detected.emotion_happy.notna()))
    for block, data, feature in [
        ("object", combo, "person_animal"), ("emotion", emotions, "emotion_group"), ("emotion", smiling, "smile_proxy"),
        ("demographics", demographics, "gender"), ("text_quality", frame, "has_text"),
        ("background_scene", scenes, "scene_group"),
    ]:
        for scale in SCALES:
            groups = group_data(data, feature, scale)
            if len(groups) < 2 or min(map(len, groups.values())) < 5:
                continue
            h, p, effect = omnibus(groups)
            rows.append(dict(block=block, feature=feature, scale=scale, n=sum(map(len, groups.values())),
                             test="Kruskal-Wallis", statistic=h, effect=effect, p=p))
            for group, values in groups.items():
                q1, median, q3 = np.quantile(values, [.25, .5, .75])
                descriptions.append(dict(block=block, feature=feature, scale=scale, group=group,
                                         n=len(values), q1=q1, median=median, q3=q3))
    table = pd.DataFrame(rows)
    table["p_bh"] = adjust(table.p, "bh")
    table["significant"] = table.p_bh < .05
    table.to_csv(output / "exploratory_summary.csv", index=False)
    pd.DataFrame(descriptions).to_csv(output / "exploratory_groups.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/avatar_features_all.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/hypotheses")
    args = parser.parse_args()
    frame = pd.read_csv(args.data, dtype={"id": str})
    if frame.id.isna().any() or frame.id.duplicated().any():
        raise ValueError("Missing or repeated participant IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    primary = confirmatory(frame, args.output)
    extra = exploratory(frame, args.output)
    print(primary[primary.significant].to_string(index=False))
    print(extra[extra.significant].sort_values("p_bh").to_string(index=False))


if __name__ == "__main__":
    main()
