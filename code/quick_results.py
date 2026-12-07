import os
import pandas as pd
import numpy as np
from scipy.stats import kruskal
from scikit_posthocs import posthoc_dunn
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = "data"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# 1. Загрузка
df_obj = pd.read_csv(os.path.join(DATA_DIR, "avatar_object_features.csv"))
df_emo = pd.read_csv(os.path.join(DATA_DIR, "emotions_features.csv"))
df_dem = pd.read_csv(os.path.join(DATA_DIR, "demographics_features.csv"))

# Объединяем
df = pd.merge(df_obj, df_emo, on='id', how='left')
df = pd.merge(df, df_dem, on='id', how='left')

# Оставляем только тех, у кого есть лицо (для демографии и эмоций)
df_faces = df[df['gender'] != 'NoFace'].copy()
print(f"Всего записей с лицом: {len(df_faces)}")

# 2. Новые группировки
df_faces['is_smiling'] = (df_faces['emotion_happy'] > 40).astype(int)
df_faces['has_animal'] = (df_faces['animals_count'] > 0).astype(int)

# Возрастные группы
def age_group(age):
    if age < 25: return '<25'
    elif age <= 35: return '25-35'
    else: return '>35'
df_faces['age_group'] = df_faces['age'].apply(age_group)

# Декартово произведение: только человек vs человек+животное
def person_animal(row):
    if row['persons_count'] > 0 and row['animals_count'] > 0: return 'Person+Animal'
    elif row['persons_count'] > 0: return 'Only Person'
    elif row['animals_count'] > 0: return 'Only Animal'
    else: return 'Neither'
df_faces['combo'] = df_faces.apply(person_animal, axis=1)

# 3. Функция для сравнения групп
def compare_groups(df, group_col, group_order=None, title=""):
    bf_scales = ['BF1', 'BF2', 'BF3', 'BF4', 'BF5']
    results = []
    print(f"\n=== Сравнение по {group_col} ===")
    
    for bf in bf_scales:
        groups = [df[df[group_col] == g][bf].dropna() for g in df[group_col].unique()]
        groups = [g for g in groups if len(g) > 5]
        if len(groups) > 1:
            H, p = kruskal(*groups)
            results.append({'scale': bf, 'H': round(H, 2), 'p': round(p, 4), 'significant': p < 0.05})
            print(f"{bf}: H={H:.2f}, p={p:.4f} {'(ЗНАЧИМО)' if p < 0.05 else ''}")
    
    return pd.DataFrame(results)

# Сравнения
res_gender = compare_groups(df_faces, 'gender', title="Пол")
res_smile = compare_groups(df_faces, 'is_smiling', title="Улыбка")
res_age = compare_groups(df_faces, 'age_group', title="Возраст")
res_combo = compare_groups(df_faces, 'combo', title="Комбинация человек/животное")

# Сохраняем результаты
for name, res in [('gender', res_gender), ('smile', res_smile), ('age', res_age), ('combo', res_combo)]:
    if not res.empty:
        res.to_csv(os.path.join(RESULTS_DIR, f"quick_{name}_results.csv"), index=False)

# 4. Визуализация (Boxplots для значимых)
# Например, пол и BF1 (если значимо)
def plot_box(df, group_col, bf, title):
    plt.figure(figsize=(6, 4))
    sns.boxplot(x=group_col, y=bf, data=df)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f"box_{group_col}_{bf}.png"), dpi=120)
    plt.close()

# Строим boxplot для тех, где p < 0.05 (если есть)
for group_col, res_df in [('gender', res_gender), ('is_smiling', res_smile), ('age_group', res_age), ('combo', res_combo)]:
    for _, row in res_df.iterrows():
        if row['significant']:
            plot_box(df_faces, group_col, row['scale'], f"{row['scale']} по {group_col}")

print("\n✅ Быстрые результаты сохранены в папку results/")
print("Открой файлы quick_*.csv и изображения box_*.png")