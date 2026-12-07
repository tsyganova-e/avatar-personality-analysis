import pandas as pd
from scipy.stats import kruskal
from scikit_posthocs import posthoc_dunn
import os

DATA_DIR = "data"
df_obj = pd.read_csv(os.path.join(DATA_DIR, "avatar_object_features.csv"))
df_dem = pd.read_csv(os.path.join(DATA_DIR, "demographics_features.csv"))
df = pd.merge(df_obj, df_dem, on='id', how='left')
df_faces = df[df['gender'] != 'NoFace'].copy()

def person_animal(row):
    if row['persons_count'] > 0 and row['animals_count'] > 0: return 'Person+Animal'
    elif row['persons_count'] > 0: return 'Only Person'
    elif row['animals_count'] > 0: return 'Only Animal'
    else: return 'Neither'
df_faces['combo'] = df_faces.apply(person_animal, axis=1)

# Выводим размеры групп
print("Размеры групп:", df_faces['combo'].value_counts().to_dict())

# Смотрим средние баллы
print("\n=== СРЕДНИЕ БАЛЛЫ ПО ГРУППАМ ===")
means = df_faces.groupby('combo')[['BF1', 'BF3']].mean().round(2)
print(means)

# Делаем попарные сравнения (Данн) для BF1 и BF3
for bf in ['BF1', 'BF3']:
    print(f"\n=== ПОПАРНЫЕ СРАВНЕНИЯ ДЛЯ {bf} ===")
    dunn = posthoc_dunn(df_faces, val_col=bf, group_col='combo', p_adjust='bonferroni')
    # Выводим только значимые пары
    for i in dunn.index:
        for j in dunn.columns:
            if i < j and dunn.loc[i, j] < 0.05:
                print(f"{i} vs {j}: p_adj = {dunn.loc[i, j]:.4f}")