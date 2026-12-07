import pandas as pd
import numpy as np
from scipy.stats import shapiro, normaltest, kstest
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import os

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
    log("АНАЛИЗ: check_normality.py (проверка нормальности шкал BF)", logf)
    log("=" * 70, logf)

    df = pd.read_csv(DATA_CSV)
    bf_cols = ['BF1', 'BF2', 'BF3', 'BF4', 'BF5']

    log(f"Выборка: N = {len(df)}", logf)
    log("", logf)

    results = []
    for col in bf_cols:
        data = df[col].dropna()
        n = len(data)
        stat_sw, p_sw = shapiro(data)
        stat_da, p_da = normaltest(data)
        stat_ks, p_ks = kstest(data, 'norm', args=(data.mean(), data.std()))
        verdict = "Нормальное" if p_da > 0.05 else "Не нормальное"
        results.append({'Шкала': col, 'n': n, 'Среднее': round(data.mean(), 2),
                        'Ст.откл': round(data.std(), 2),
                        'Асимметрия': round(data.skew(), 3),
                        'Эксцесс': round(data.kurtosis(), 3),
                        'Shapiro_p': round(p_sw, 6),
                        'D_Agostino_p': round(p_da, 6),
                        'KS_p': round(p_ks, 6),
                        'Вывод': verdict})

        # Гистограмма + Q-Q plot
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(data, kde=True, ax=axes[0], color='steelblue', stat='density')
        xmin, xmax = axes[0].get_xlim()
        x = np.linspace(xmin, xmax, 100)
        p = stats.norm.pdf(x, data.mean(), data.std())
        axes[0].plot(x, p, 'r--', label='Нормальное распределение')
        axes[0].set_title(f'{col}: гистограмма')
        axes[0].legend()
        stats.probplot(data, dist="norm", plot=axes[1])
        axes[1].set_title(f'{col}: Q-Q plot')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, f"normality_{col}.png"), dpi=120)
        plt.close()

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(RESULTS_DIR, "normality_test_results.csv"), index=False)

    log("Результаты проверки нормальности:", logf)
    log(results_df.to_string(index=False), logf)
    log("", logf)
    log("Интерпретация: если p-value < 0.05, гипотеза о нормальности отвергается.", logf)
    log("Это обосновывает использование непараметрических тестов (Краскел-Уоллис, Данн).", logf)
    log(f"Гистограммы и Q-Q plots сохранены в папке {PLOTS_DIR}/", logf)
    log("\n" + "=" * 70 + "\n", logf)