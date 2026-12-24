"""Quality of counting and detection on the labelled subset."""
import ast
import numpy as np
import pandas as pd
from scipy import stats

from study_data import SCALES

ANIMALS = set("bird cat dog horse sheep cow elephant bear zebra giraffe".split())


def safe_div(a, b):
    return a / b if b else np.nan


def measure(truth, predicted):
    valid = truth.notna() & predicted.notna()
    x, y = truth[valid], predicted[valid]
    t, p = x.gt(0), y.gt(0)
    tp, fp, fn, tn = [int(a.sum()) for a in (t & p, ~t & p, t & ~p, ~t & ~p)]
    return dict(n=len(x), TP=tp, FP=fp, FN=fn, TN=tn,
                precision=safe_div(tp, tp+fp), recall=safe_div(tp, tp+fn),
                F1=safe_div(2*tp, 2*tp+fp+fn), accuracy=(t == p).mean(),
                exact=(x == y).mean(), MAE=(x-y).abs().mean(),
                bias=(y-x).mean())


def parse_objects(value):
    items = ast.literal_eval(value)
    if not isinstance(items, list):
        raise ValueError("all_objects должен быть списком")
    result = []
    for item in items:
        name, score = item.rsplit(" (", 1)
        confidence = float(score.removesuffix(")"))
        if not 0 <= confidence <= 1:
            raise ValueError("Оценка уверенности вне [0,1]")
        result.append((name, confidence))
    return result


def threshold_tests(base, manual):
    boxes = base.all_objects.map(parse_objects)
    rows = []
    for threshold in (.25, .30, .35, .40, .50, .60):
        labels = boxes.map(lambda row: [kind for kind, score in row if score >= threshold])
        for feature, counts in [
            ("persons", labels.map(lambda row: row.count("person"))),
            ("animals", labels.map(lambda row: sum(kind in ANIMALS for kind in row))),
        ]:
            if threshold == .25 and not counts.equals(base[feature + "_count"]):
                raise ValueError("Подсчёт из all_objects не совпадает с исходным CSV")
            predicted = manual.id.map(dict(zip(base.id, counts)))
            rows.append(dict(feature=feature, threshold=threshold, positive=int(counts.gt(0).sum()),
                             **measure(manual[feature+"_manual"], predicted),
                             **{s: stats.spearmanr(counts, base[s]).statistic for s in SCALES}))
    return pd.DataFrame(rows)


def paired_catalog(catalog, manual):
    overlap = catalog.merge(manual[["id", "faces_manual", "persons_manual"]],
                            on="id", validate="one_to_one")
    rows = []
    for name, feature in [("faces", "faces"), ("people_total", "persons")]:
        data = overlap.dropna(subset=[name+"_db", feature+"_manual"])
        truth = data[feature+"_manual"]
        for model, column in [("catalog", name+"_db"), ("baseline", feature+"_count")]:
            rows.append(dict(feature=feature, model=model, n=len(data),
                             correct=int(data[column].eq(truth).sum()),
                             MAE=(data[column]-truth).abs().mean()))
    return pd.DataFrame(rows), len(overlap)
