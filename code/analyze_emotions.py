import pandas as pd
import numpy as np
from scipy.stats import kruskal, spearmanr
from scikit_posthocs import posthoc_dunn
import os

# Пути
AVATAR_CSV = "data/avatar_object_features.csv"
EMOTIONS_CSV = "data/emotions_features.csv"
RESULTS_DIR = "results"
LOG_FILE = os.path.join(RESULTS_DIR, "all_results.txt")

os.makedirs(RESULTS_DIR, exist_ok=True)

def log(msg, f=None):
    print(msg)
    if f:
        f.write(msg + "\n")

with open(LOG_FILE, "a", encoding="utf-8") as logf:
    log("=" * 70, logf)
    log("АНАЛИЗ: analyze_emotions.py (Связь эмоций и Big Five)", logf)
    log("=" * 70, logf)

    # 1. Загрузка и объединение данных
    df_avatar = pd.read_csv(AVATAR_CSV)
    df_emotions = pd.read_csv(EMOTIONS_CSV)
    
    # Объединяем по id
    df = pd.merge(df_avatar, df_emotions, on='id')
    
    # ФИЛЬТРАЦИЯ: Оставляем только те фото, где были найдены лица
    # (Так как DeepFace с enforce_detection=False мог выдать эмоции даже для пейзажа)
    df_faces = df[df['faces_count'] > 0].copy()
    
    log(f"Всего записей после объединения: {len(df)}", logf)
    log(f"Записей с лицами (для анализа эмоций): {len(df_faces)}", logf)
    
    # Смотрим, какие эмоции преобладают
    emotion_counts = df_faces['dominant_emotion'].value_counts()
    log("\nРаспределение доминирующих эмоций на аватарках с лицами:", logf)
    log(emotion_counts.to_string(), logf)
    
    # Для статистики объединим редкие эмоции (disgust, surprise) в группу 'other'
    # чтобы в каждой группе было хотя бы > 5-10 человек
    rare_emotions = ['disgust', 'surprise']
    df_faces['emotion_group'] = df_faces['dominant_emotion'].replace(rare_emotions, 'other')

    # 2. Проверка гипотез (Краскел-Уоллис)
    bf_scales = ['BF1', 'BF2', 'BF3', 'BF4', 'BF5']
    log("\n=== РЕЗУЛЬТАТЫ КРАСКЕЛА-УОЛЛИСА (Эмоция vs Big Five) ===", logf)
    
    kw_results = []
    for bf in bf_scales:
        groups = [df_faces[df_faces['emotion_group'] == e][bf].dropna() for e in df_faces['emotion_group'].unique()]
        # Проверяем, что во всех группах есть данные
        if len(groups) > 1 and all(len(g) > 5 for g in groups):
            H, p = kruskal(*groups)
            kw_results.append({'scale': bf, 'H': round(H, 3), 'p': round(p, 4), 'significant': 'yes' if p < 0.05 else 'no'})
            log(f"{bf}: H = {H:.2f}, p = {p:.4f} {'(ЗНАЧИМО!)' if p < 0.05 else ''}", logf)
            # Если значимо, делаем post-hoc
            if p < 0.05:
                dunn = posthoc_dunn(df_faces, val_col=bf, group_col='emotion_group', p_adjust='bonferroni')
                # Выводим только значимые пары
                for i in dunn.index:
                    for j in dunn.columns:
                        if i < j and dunn.loc[i, j] < 0.05:
                            log(f"   Различие: {i} vs {j} (p_adj = {dunn.loc[i, j]:.4f})", logf)

    # 3. Корреляционный анализ (Вероятности эмоций vs Big Five)
    log("\n=== КОРРЕЛЯЦИИ СПИРМЕНА (Вероятности эмоций vs Big Five) ===", logf)
    
    emotion_cols = ['emotion_happy', 'emotion_neutral', 'emotion_angry', 'emotion_fear', 'emotion_sad']
    corr_results = []
    
    for emo in emotion_cols:
        for bf in bf_scales:
            valid = df_faces[[emo, bf]].dropna()
            rho, p = spearmanr(valid[emo], valid[bf])
            if p < 0.05: # Выводим только значимые
                corr_results.append({'emotion': emo, 'scale': bf, 'rho': round(rho, 3), 'p': round(p, 4)})
                log(f"{emo} <-> {bf}: ρ = {rho:.3f}, p = {p:.4f}", logf)
                
    if len(corr_results) == 0:
        log("Значимых корреляций между вероятностями эмоций и чертами не найдено.", logf)
    else:
        pd.DataFrame(corr_results).to_csv(os.path.join(RESULTS_DIR, "emotion_correlations.csv"), index=False)

    log("\nАнализ завершен.", logf)
    log("=" * 70 + "\n", logf)