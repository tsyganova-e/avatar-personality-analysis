"""Group tests for photos and separate rank correlations by account."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from study_data import COUNTS, SCALES, USER


def adjust(p_values, method="bh"):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Поправка требует конечных p-value от 0 до 1")
    if len(p) == 0:
        return p
    if method == "bh":
        return stats.false_discovery_control(p, method="bh")
    if method != "holm":
        raise ValueError(f"Неизвестная поправка: {method}")
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.maximum.accumulate(
        p[order] * np.arange(len(p), 0, -1)))
    return result


def rho_p(x, y):
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 5 or valid.nunique().min() < 2:
        return np.nan, np.nan, len(valid)
    rho, p = stats.spearmanr(valid.x, valid.y)
    return float(rho), float(p), len(valid)


def dunn(groups):
    values = np.concatenate(list(groups.values()))
    ranks = stats.rankdata(values)
    n = len(values)
    ties = np.unique(values, return_counts=True)[1]
    variance = n * (n + 1) / 12 - np.sum(ties**3 - ties) / (12 * (n - 1))
    ranked = dict(zip(groups, np.split(ranks, np.cumsum(
        [len(v) for v in groups.values()])[:-1])))
    for (a, x), (b, y) in combinations(ranked.items(), 2):
        z = (x.mean() - y.mean()) / np.sqrt(variance * (1/len(x) + 1/len(y)))
        yield a, b, z, 2 * stats.norm.sf(abs(z))


def object_tests(base):
    tests, pairs, descriptions = [], [], []
    for i, feature in enumerate(COUNTS, 1):
        for scale in SCALES:
            data = base.assign(group=base[feature].clip(upper=2))
            groups = {str(g): d[scale].to_numpy()
                      for g, d in data.groupby("group", sort=True)}
            if set(groups) != {"0", "1", "2"} or min(map(len, groups.values())) < 5:
                raise ValueError(f"{feature}/{scale}: недостаточно данных в группе")
            groups["2+"] = groups.pop("2")
            h, p = stats.kruskal(*groups.values())
            n = sum(map(len, groups.values()))
            record = dict(hypothesis=f"H{i}", feature=feature, scale=scale)
            tests.append(dict(record, n=n, H=h, p=p, eta2_H=max(0, (h-2)/(n-3))))
            for group, values in groups.items():
                q1, median, q3 = np.quantile(values, [.25, .5, .75])
                descriptions.append(dict(record, group=group, n=len(values),
                                         q1=q1, median=median, q3=q3))
            for a, b, z, p_pair in dunn(groups):
                pairs.append(dict(record, group_a=a, group_b=b, z=z, p=p_pair))
    tests, pairs, descriptions = map(pd.DataFrame, (tests, pairs, descriptions))
    tests["p_holm_20"] = adjust(tests.p, "holm")
    tests["significant"] = tests.p_holm_20 < .05
    pairs["p_holm_60"] = adjust(pairs.p, "holm")
    pairs = pairs.merge(tests[["hypothesis", "scale", "significant"]].rename(
        columns={"significant": "omnibus_significant"}),
        on=["hypothesis", "scale"], validate="many_to_one")
    pairs["significant"] = pairs.omnibus_significant & pairs.p_holm_60.lt(.05)
    return tests, pairs, descriptions


def account_table(frame, feature):
    return frame[[USER, feature, *SCALES]].dropna(subset=[feature]).groupby(
        USER, sort=True)[[feature, *SCALES]].mean()


def bootstrap_ranks(accounts, feature, rng, samples=2000):
    """Percentile intervals from resampling independent accounts."""
    values = accounts[[feature, *SCALES]].to_numpy(dtype=float)
    n = len(values)
    if n < 5:
        return np.full((len(SCALES), 2), np.nan)
    results = []
    for start in range(0, samples, 100):
        batch = min(100, samples - start)
        ranks = stats.rankdata(values[rng.integers(n, size=(batch, n))], axis=1)
        ranks -= ranks.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(ranks, axis=1, keepdims=True)
        normalized = np.divide(ranks, norms, out=np.full_like(ranks, np.nan), where=norms > 0)
        results.extend((normalized[:, :, 0, None] * normalized[:, :, 1:]).sum(axis=1))
    return np.nanquantile(results, [.025, .975], axis=0).T


def account_tests(sources, bootstrap=False):
    rows = []
    rng = np.random.default_rng(2026)
    for feature, frame in sources:
        accounts = account_table(frame, feature)
        intervals = bootstrap_ranks(accounts, feature, rng) if bootstrap else None
        for i, scale in enumerate(SCALES):
            rho, p, n = rho_p(accounts[feature], accounts[scale])
            photo_rho, _, photos = rho_p(frame[feature], frame[scale])
            record = dict(feature=feature, scale=scale, photos=photos, accounts=n,
                          rho_photo=photo_rho, rho_account=rho, p=p)
            if intervals is not None:
                record.update(ci_low=intervals[i, 0], ci_high=intervals[i, 1])
            rows.append(record)
    result = pd.DataFrame(rows)
    # This fixed family includes all planned comparisons. Non-testable rows
    # retain missing p/q and count conservatively as p=1 for the correction.
    tested = result.p.notna()
    result["q"] = np.where(tested, adjust(result.p.fillna(1)), np.nan)
    result["significant"] = result.q.lt(.05)
    return result


def combo_tests(base):
    frame = base.assign(combo=np.select(
        [base.persons_count.gt(0) & base.animals_count.gt(0),
         base.persons_count.gt(0), base.animals_count.gt(0)],
        ["both", "person_only", "animal_only"], default="neither"))
    tests, pairs = [], []
    for scale in SCALES:
        groups = {name: part[scale].to_numpy() for name, part in frame.groupby("combo")}
        h, p = stats.kruskal(*groups.values())
        tests.append(dict(scale=scale, H=h, p=p, n=len(frame)))
        for a, b, z, pair in dunn(groups):
            pairs.append(dict(scale=scale, group_a=a, group_b=b, z=z, p=pair))
    tests, pairs = map(pd.DataFrame, (tests, pairs))
    pairs["p_holm_30"] = adjust(pairs.p, "holm")
    return tests, pairs
