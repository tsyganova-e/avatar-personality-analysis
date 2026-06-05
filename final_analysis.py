import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
import warnings
warnings.filterwarnings("ignore")

from scipy.stats import pearsonr, spearmanr, kruskal
from scikit_posthocs import posthoc_dunn
import matplotlib.pyplot as plt
import seaborn as sns

# ================= НАСТРОЙКИ =================
DATA_DIR = r"C:\Users\User\Desktop\Курсовая работа"   # Папка с проектом
PHOTO_DIR = os.path.join(DATA_DIR, "BF_photo")
CSV_PATH = os.path.join(DATA_DIR, "st-data-bf-anon.csv")   # Файл с оценками
FEATURES_CSV = os.path.join(DATA_DIR, "avatar_object_features.csv")
# ==============================================

# ---------- Класс для извлечения признаков ----------
class ObjectFeatureExtractor:
    def __init__(self, yolo_model='yolov8m.pt', confidence=0.25):
        self.detector = YOLO(yolo_model)
        self.confidence = confidence
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.animal_classes = {'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
                               'elephant', 'bear', 'zebra', 'giraffe'}

    def _detect_faces(self, img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return [{'bbox': [x, y, x+w, y+h], 'confidence': 1.0} for (x, y, w, h) in faces]

    def _detect_objects(self, img_bgr):
        results = self.detector(img_bgr, conf=self.confidence, verbose=False)
        objects = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                cls_name = self.detector.names[cls_id]
                bbox = [int(c) for c in box.xyxy[0].tolist()]
                conf = float(box.conf[0])
                objects.append({'class': cls_name, 'bbox': bbox, 'confidence': conf})
        return objects

    def extract_features(self, image_path):
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            return None
        faces = self._detect_faces(img_bgr)
        objects = self._detect_objects(img_bgr)

        faces_count = len(faces)
        persons_count = len([o for o in objects if o['class'] == 'person'])
        animals_count = len([o for o in objects if o['class'] in self.animal_classes])
        unique_classes = len(set(o['class'] for o in objects))

        return {
            'faces_count': faces_count,
            'persons_count': persons_count,
            'animals_count': animals_count,
            'unique_classes': unique_classes
        }

# ---------- Шаг 1: Извлечение признаков ----------
if not os.path.exists(FEATURES_CSV):
    print("Извлекаю признаки...")
    df_bf = pd.read_csv(CSV_PATH)
    print("Загружено записей:", len(df_bf))
    extractor = ObjectFeatureExtractor()
    features_list = []
    for idx, row in df_bf.iterrows():
        user_id = str(row['id'])
        img_path = os.path.join(PHOTO_DIR, f"{user_id}.jpg")
        if not os.path.exists(img_path):
            img_path = os.path.join(PHOTO_DIR, f"{user_id}.png")
        if not os.path.exists(img_path):
            continue
        feats = extractor.extract_features(img_path)
        if feats is None:
            continue
        feats['id'] = user_id
        for bf_col in ['BF1','BF2','BF3','BF4','BF5']:
            feats[bf_col] = row[bf_col]
        features_list.append(feats)
    df_features = pd.DataFrame(features_list)
    df_features.to_csv(FEATURES_CSV, index=False)
    print(f"Сохранено {len(df_features)} записей в {FEATURES_CSV}")
else:
    print("Признаки уже извлечены, загружаю готовый CSV...")
    df_features = pd.read_csv(FEATURES_CSV)

print(f"Всего записей: {len(df_features)}")

# ---------- Шаг 2: Анализ ----------
features = ['faces_count', 'persons_count', 'animals_count', 'unique_classes']
bf_cols = ['BF1','BF2','BF3','BF4','BF5']

# Группировка 0, 1, 2+
for col in features:
    df_features[col + '_group'] = pd.cut(df_features[col], bins=[-1, 0, 1, np.inf], labels=['0','1','2+'])

# Хитмап
corr_matrix = df_features[features + bf_cols].corr(method='spearman')
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1, square=True)
plt.title("Correlation Heatmap (Spearman ρ)")
plt.tight_layout()
plt.savefig(os.path.join(DATA_DIR, "heatmap.png"), dpi=150)
plt.close()
print("Хитмап сохранён в heatmap.png")

# Корреляции
rows = []
for feat in features:
    for bf in bf_cols:
        valid = df_features[[feat, bf]].dropna()
        r, pr = pearsonr(valid[feat], valid[bf])
        rho, psp = spearmanr(valid[feat], valid[bf])
        rows.append((feat, bf, round(r, 3), round(pr, 4), round(rho, 3), round(psp, 4)))
corr_df = pd.DataFrame(rows, columns=['feature','bf_scale','pearson_r','pearson_p','spearman_rho','spearman_p'])
corr_df.to_csv(os.path.join(DATA_DIR, "correlation_results.csv"), index=False)
print("Таблица корреляций сохранена в correlation_results.csv")

# Значимые корреляции
sign_corr = corr_df[(corr_df['pearson_p']<0.05) | (corr_df['spearman_p']<0.05)]
print("\n=== ЗНАЧИМЫЕ КОРРЕЛЯЦИИ (p<0.05) ===")
print(sign_corr.to_string(index=False))

# Критерий Краскела-Уоллиса
kw_results = []
for feat in features:
    group_col = feat + '_group'
    for bf in bf_cols:
        groups = [df_features[df_features[group_col]==g][bf].dropna() for g in ['0','1','2+']]
        if all(len(g)>=5 for g in groups):
            H, p = kruskal(*groups)
            kw_results.append((feat, bf, round(H, 3), round(p, 4)))
kw_df = pd.DataFrame(kw_results, columns=['feature','scale','H','p'])
kw_sign = kw_df[kw_df['p']<0.05]
print("\n=== ЗНАЧИМЫЕ РЕЗУЛЬТАТЫ КРАСКЕЛА-УОЛЛИСА (p<0.05) ===")
print(kw_sign.to_string(index=False))

# Попарные сравнения Данна
posthoc_data = []
for _, row in kw_sign.iterrows():
    feat, bf = row['feature'], row['scale']
    group_col = feat + '_group'
    dunn = posthoc_dunn(df_features, val_col=bf, group_col=group_col, p_adjust='bonferroni')
    for g1 in ['0','1','2+']:
        for g2 in ['0','1','2+']:
            if g1 < g2 and dunn.loc[g1, g2] < 0.05:
                med1 = df_features[df_features[group_col]==g1][bf].median()
                med2 = df_features[df_features[group_col]==g2][bf].median()
                direction = f"{g1}>{g2}" if med1 > med2 else f"{g2}>{g1}"
                posthoc_data.append((feat, bf, f"{g1} vs {g2}", round(dunn.loc[g1, g2], 4), direction))
post_df = pd.DataFrame(posthoc_data, columns=['feature','scale','comparison','p_adj','direction'])
print("\n=== ПОПАРНЫЕ СРАВНЕНИЯ (p_adj<0.05) ===")
print(post_df.to_string(index=False))