"""Reproduce the verifiable statistics of the 2026 coursework."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from study_data import (CATALOG_FEATURES, COUNTS, MANUAL_FEATURES, SCALES, USER,
                        load_base, load_catalog, load_manual)
from study_metrics import measure, paired_catalog, threshold_tests
from study_statistics import account_tests, adjust, combo_tests, object_tests

ROOT = Path(__file__).resolve().parents[1]


def verify_archive(path):
    frame = pd.read_csv(path)
    if len(frame) != 300 or frame[["feature", "scale"]].duplicated().any():
        raise ValueError("Ожидалось 300 уникальных проверок в архивной сводке")
    frame["q_recalculated"] = adjust(frame.p)
    if not np.allclose(frame.q_recalculated, frame.p_bh, rtol=1e-8, atol=1e-12):
        raise ValueError("Поправка BH в архивной сводке не воспроизводится")
    frame["significant"] = frame.q_recalculated.lt(.05)
    return frame


def plot_results(base, automatic, thresholds, output):
    labels = ["Лица", "Люди", "Животные", "Классы объектов",
              "Цветные пиксели", "Медиана яркости", "Разброс яркости", "Строки текста"]
    matrix = automatic.pivot(index="feature", columns="scale", values="rho_account")
    matrix = matrix.reindex([*COUNTS, *CATALOG_FEATURES])[SCALES]
    marked = automatic.pivot(index="feature", columns="scale", values="significant").reindex(matrix.index)[SCALES]
    fig, ax = plt.subplots(figsize=(8, 4.7))
    image = ax.imshow(matrix.to_numpy(), cmap="RdBu", vmin=-.3, vmax=.3, aspect="auto")
    ax.set_xticks(range(5), SCALES)
    ax.set_yticks(range(8), labels)
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        ax.text(j, i, f"{value:.3f}" + ("*" if marked.iloc[i, j] else ""),
                ha="center", va="center", color="white" if abs(value) > .16 else "#182133")
    fig.colorbar(image, ax=ax, label="Коэффициент Спирмена")
    ax.set_title("Корреляции на уровне аккаунтов (* q < 0,05)")
    fig.tight_layout()
    fig.savefig(output / "account_correlations.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    groups = base.persons_count.clip(upper=2)
    for scale, ax in zip(["BF1", "BF3"], axes):
        ax.boxplot([base.loc[groups.eq(i), scale] for i in range(3)], showfliers=False,
                   tick_labels=[f"{label} ({groups.eq(i).sum()})" for i, label in enumerate(["0", "1", "2+"])])
        ax.set_title(scale)
        ax.set_xlabel("Число людей (снимков)")
        ax.set_ylabel("Баллы 5PFQ")
    fig.tight_layout()
    fig.savefig(output / "people_groups.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5))
    for ax, metric in zip(axes, ["F1", "MAE"]):
        for feat, label in [("persons", "Люди"), ("animals", "Животные")]:
            data = thresholds[thresholds.feature.eq(feat)]
            ax.plot(data.threshold, data[metric], "o-", label=label)
        ax.set_xlabel("Порог уверенности")
        ax.set_ylabel(metric)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "thresholds.png", dpi=180)
    plt.close(fig)


def run(data_dir, catalog_path, archive_path, output):
    output.mkdir(parents=True, exist_ok=True)
    base = load_base(data_dir)
    manual = load_manual(data_dir, base)
    catalog = load_catalog(catalog_path, base)
    archive = verify_archive(archive_path)
    tests, dunn, descriptions = object_tests(base)
    combo, combo_pairs = combo_tests(base)
    combo_archive = archive.loc[archive.feature.eq("person_animal"), ["scale", "p", "significant"]]
    if len(combo_archive) != 5:
        raise ValueError("Не найдена архивная серия H5")
    combo = combo.merge(combo_archive.rename(columns={"p": "p_archive", "significant": "significant_archive"}),
                        on="scale", validate="one_to_one")
    if not np.allclose(combo.p, combo.p_archive, rtol=1e-8, atol=1e-12):
        raise ValueError("Серия H5 не совпадает с архивными p-value")
    combo_pairs = combo_pairs.merge(combo[["scale", "significant_archive"]], on="scale")
    combo_pairs["significant"] = combo_pairs.significant_archive & combo_pairs.p_holm_30.lt(.05)
    automatic = account_tests([(f, base) for f in COUNTS] +
                              [(f, catalog) for f in CATALOG_FEATURES], bootstrap=True)
    human = account_tests([(f, manual) for f in MANUAL_FEATURES])
    metric_rows = [dict(feature=f, **measure(manual[f+"_manual"], manual[f+"_count"]))
                   for f in ["faces", "persons", "animals"]]
    # Preserve the annotation as received; report sensitivity without changing it.
    ambiguous = manual.persons_manual.eq(0) & (
        manual.faces_manual.gt(0) | manual.torso.eq(1) | manual.wrist.eq(1))
    sensitivity = []
    for label, sample in [("all", manual), ("without_ambiguous", manual.loc[~ambiguous])]:
        for feature in ["faces", "persons", "animals"]:
            sensitivity.append(dict(sample=label, feature=feature,
                **measure(sample[feature+"_manual"], sample[feature+"_count"])))
    thresholds = threshold_tests(base, manual)
    paired, overlap = paired_catalog(catalog, manual)
    same_sample = []
    for name in ["faces", "persons", "animals"]:
        subset = manual.dropna(subset=[name+"_manual"])
        for feature in (name+"_manual", name+"_count"):
            same_sample.append(account_tests([(feature, subset)]).drop(columns=["q", "significant"]))
    comparison = pd.concat(same_sample, ignore_index=True)
    duplicate_sensitivity = []
    clean = catalog.loc[~catalog.is_duplicate.fillna(False)]
    for feature in CATALOG_FEATURES:
        for scale in SCALES:
            x = catalog[[feature, scale]].dropna()
            y = clean[[feature, scale]].dropna()
            duplicate_sensitivity.append(dict(feature=feature, scale=scale,
                n_all=len(x), n_without_flagged=len(y),
                rho_all=stats.spearmanr(x[feature], x[scale]).statistic,
                rho_without_flagged=stats.spearmanr(y[feature], y[scale]).statistic))
    users = base.groupby(USER)[SCALES].first()
    scale_summary = pd.DataFrame(dict(mean=users.mean(), std=users.std(),
        q1=users.quantile(.25), median=users.median(), q3=users.quantile(.75))).rename_axis("scale").reset_index()
    distribution = base.groupby(USER).size().value_counts().sort_index().rename_axis("photos_per_account").reset_index(name="accounts")
    distribution["photos"] = distribution.photos_per_account * distribution.accounts
    count_distribution = pd.DataFrame([
        dict(feature=f, zero=int(base[f].eq(0).sum()), one=int(base[f].eq(1).sum()),
             two_plus=int(base[f].ge(2).sum())) for f in COUNTS])
    manual_coverage = pd.DataFrame([
        dict(feature=f, available=int(manual[f].notna().sum()),
             positive=int(manual[f].gt(0).sum()), zero=int(manual[f].eq(0).sum()),
             missing=int(manual[f].isna().sum()), accounts=int(manual.loc[manual[f].notna(), USER].nunique()))
        for f in MANUAL_FEATURES])
    catalog_coverage = pd.DataFrame([
        dict(feature=k, number_available=int(catalog[k+"_db"].notna().sum()),
             positive_presence=int(catalog[k+"_presence"].eq(True).sum()))
        for k in ["faces", "people_total"]])
    files = {
        "scale_summary": scale_summary, "account_distribution": distribution,
        "object_distribution": count_distribution, "manual_coverage": manual_coverage,
        "catalog_coverage": catalog_coverage,
        "catalog_status": catalog.groupby(["pixel_status", "previous_annotation_status"], dropna=False).size().reset_index(name="n"),
        "primary_summary": tests, "primary_dunn": dunn, "primary_groups": descriptions,
        "combo_omnibus": combo, "combo_dunn": combo_pairs,
        "account_automatic": automatic, "account_manual": human,
        "manual_metrics": pd.DataFrame(metric_rows), "manual_sensitivity": pd.DataFrame(sensitivity), "thresholds": thresholds,
        "catalog_paired": paired, "paired_account_correlations": comparison,
        "catalog_duplicate_sensitivity": pd.DataFrame(duplicate_sensitivity),
        "archive_bh_recalculated": archive,
        "archive_summary": archive.groupby("hypothesis").significant.agg(tests="size", discoveries="sum").reset_index(),
    }
    for name, frame in files.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    summary = dict(photos=len(base), accounts=base[USER].nunique(),
                   accounts_multiple=int(base.groupby(USER).size().gt(1).sum()),
                   catalog_photos=len(catalog), catalog_accounts=catalog[USER].nunique(),
                   catalog_duplicate_flags=int(catalog.is_duplicate.sum()), manual_photos=len(manual),
                   manual_accounts=manual[USER].nunique(), manual_catalog_overlap=overlap,
                   manual_ambiguous_rows=int(ambiguous.sum()),
                   primary_tests=len(tests), primary_significant=int(tests.significant.sum()),
                   archive_tests=len(archive), archive_significant=int(archive.significant.sum()),
                   automatic_tests=len(automatic), automatic_significant=int(automatic.significant.sum()),
                   manual_tests=len(human), manual_significant=int(human.significant.sum()))
    (output / "summary.json").write_text(json.dumps({k: int(v) for k,v in summary.items()},
        ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    plot_results(base, automatic, thresholds, output)
    print(json.dumps({k: int(v) for k,v in summary.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/private")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=ROOT / "results/archive/expanded_exploratory.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/reproduced")
    args = parser.parse_args()
    run(args.data_dir, args.catalog, args.archive, args.output)
