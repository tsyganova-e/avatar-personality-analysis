import os
import cv2
import pandas as pd
import numpy as np
from insightface.app import FaceAnalysis
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# Настройки путей
DATA_DIR = "data"
PHOTO_DIR = os.path.join(DATA_DIR, "BF_photo")
FEATURES_CSV = os.path.join(DATA_DIR, "avatar_object_features.csv")
OUT_CSV = os.path.join(DATA_DIR, "demographics_features.csv")

# Создаем папку data, если ее вдруг нет
os.makedirs(DATA_DIR, exist_ok=True)

print("Загрузка модели InsightFace (при первом запуске скачает веса)...")
app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

df = pd.read_csv(FEATURES_CSV)
results = []

print("Начинаю извлечение пола и возраста...")

for idx, row in tqdm(df.iterrows(), total=len(df)):
    user_id = str(row['id'])
    img_path = os.path.join(PHOTO_DIR, f"{user_id}.jpg")
    if not os.path.exists(img_path):
        img_path = os.path.join(PHOTO_DIR, f"{user_id}.png")
        
    if not os.path.exists(img_path):
        continue

    img = cv2.imread(img_path)
    if img is None:
        continue

    try:
        faces = app.get(img)
        if len(faces) > 0:
            face = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)[0]
            gender = 'Male' if face.sex == 'M' else 'Female'
            age = int(face.age)
            results.append({'id': user_id, 'gender': gender, 'age': age})
        else:
            results.append({'id': user_id, 'gender': 'NoFace', 'age': np.nan})
    except Exception as e:
        print(f"Ошибка на картинке {user_id}: {e}")

df_demo = pd.DataFrame(results)
df_demo.to_csv(OUT_CSV, index=False)
print(f"\n✅ Готово! Данные сохранены в {OUT_CSV}")
print(f"Успешно обработано лиц: {len(df_demo[df_demo['gender'] != 'NoFace'])}")