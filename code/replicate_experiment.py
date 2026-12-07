import pandas as pd
import numpy as np
from scipy.stats import kruskal, levene
from scikit_posthocs import posthoc_dunn
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

DATA_CSV = "data/avatar_object_features.csv"
RESULTS_DIR = "results"
PLOTS_DIR = "plots"
LOG_FILE = os.path.join(RESULTS_DIR, "all_results.txt")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

def log(msg, f):
    print(msg)
    f.write(msg + "\n")

with open(LOG_FILE, "a", encoding="utf-8") as logf:
    log("=" * 70, logf)
    log("АНАЛИЗ: replicate_experiment.py (H1: семантические признаки)", logf)
    log("=" * 70, logf)

    df = pd.read_csv(DATA_CSV)
    features = ['faces_count', 'persons_count', 'animals_count', 'unique_classes']
    bf_scales = ['BF1', 'BF2', 'BF3', 'BF4', 'BF5']

    for col in features:
        df[col + '_group'] = pd.cut(df[col], bins=[-1, 0, 1, np.inf], labels=['0', '1', '2+'])

    # Описательные статистики
    desc_rows = []
    for feat in features:
        group_col = feat + '_group'
        for bf in bf_scales:
            for g in ['0', '1', '2+']:
                subset = df[df[group_col] == g][bf].dropna()
                desc_rows.append({'feature': feat, 'scale': bf, 'group': g,
                                  'n': len(subset), 'mean': round(subset.mean(), 2),
                                  'median': round(subset.median(), 2), 'std': round(subset.std(), 2)})
    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(os.path.join(RESULTS_DIR, "descriptive_stats_by_group.csv"), index=False)
    log("Описательные статистики сохранены в results/descriptive_stats_by_group.csv", logf)

    summary_rows = []
    posthoc_rows = []

    for feat in features:
        group_col = feat + '_group'
        for bf in bf_scales:
            groups = [df[df[group_col] == g][bf].dropna() for g in ['0', '1', '2+']]
            if any(len(g) < 5 for g in groups):
                continue
            n_total = sum(len(g) for g in groups)
            k = 3
            bf_stat, bf_p = levene(*groups, center='median')
            H, p = kruskal(*groups)
            epsilon_sq = (H - k + 1) / (n_total - k) if n_total > k else np.nan
            epsilon_sq = max(0, epsilon_sq)
            summary_rows.append({'feature': feat, 'scale': bf,
                                 'brown_forsythe_stat': round(bf_stat, 3),
                                 'brown_forsythe_p': round(bf_p, 4),
                                 'kruskal_H': round(H, 3),
                                 'kruskal_p': round(p, 4),
                                 'epsilon_sq': round(epsilon_sq, 4),
                                 'significant': 'yes' if p < 0.05 else 'no'})
            if p < 0.05:
                dunn = posthoc_dunn(df, val_col=bf, group_col=group_col, p_adjust='bonferroni')
                for g1, g2 in [('0','1'), ('0','2+'), ('1','2+')]:
                    posthoc_rows.append({'feature': feat, 'scale': bf,
                                         'comparison': f"{g1} vs {g2}",
                                         'p_adj': round(dunn.loc[g1, g2], 4),
                                         'significant': 'yes' if dunn.loc[g1, g2] < 0.05 else 'no'})

    summary_df = pd.DataFrame(summary_rows)
    posthoc_df = pd.DataFrame(posthoc_rows)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "kruskal_summary.csv"), index=False)
    posthoc_df.to_csv(os.path.join(RESULTS_DIR, "dunn_posthoc.csv"), index=False)

    log("\n=== Сводка критерия Краскела–Уоллиса ===", logf)
    log(summary_df.to_string(index=False), logf)
    log("\n=== Попарные сравнения Данна (p_adj < 0.05) ===", logf)
    log(posthoc_df[posthoc_df['significant'] == 'yes'].to_string(index=False), logf)

    # Boxplots
    significant_pairs = summary_df[summary_df['significant'] == 'yes'][['feature','scale']].values
    for feat, bf in significant_pairs:
        plt.figure(figsize=(6, 4))
        sns.boxplot(x=feat + '_group', y=bf, data=df, order=['0','1','2+'])
        plt.title(f"{bf} по группам {feat}")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, f"boxplot_{feat}_{bf}.png"), dpi=120)
        plt.close()
    log(f"\nBoxplots сохранены в папку plots/ ({len(significant_pairs)} шт.)", logf)

    # Heatmap p-value
    pivot_p = summary_df.pivot(index='scale', columns='feature', values='kruskal_p')
    plt.figure(figsize=(8, 5))
    sns.heatmap(pivot_p, annot=True, fmt='.4f', cmap='RdYlGn_r', vmin=0, vmax=0.05)
    plt.title("p-value критерия Краскела–Уоллиса")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "heatmap_kruskal_pvalues.png"), dpi=150)
    plt.close()
    log("Heatmap p-value сохранён в plots/heatmap_kruskal_pvalues.png", logf)
    log("\n" + "=" * 70 + "\n", logf)