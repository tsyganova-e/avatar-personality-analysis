import os
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm
import easyocr
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = "data"
PHOTO_DIR = os.path.join(DATA_DIR, "BF_photo")
FEATURES_CSV = os.path.join(DATA_DIR, "avatar_object_features.csv")
OUT_CSV = os.path.join(DATA_DIR, "text_quality_features.csv")

# Инициализируем EasyOCR (он скачает модели при первом запуске)
reader = easyocr.Reader(['en', 'ru'], gpu=False)

df = pd.read_csv(FEATURES_CSV)
results = []

print("Извлечение текста и качества фото (может занять 5-10 минут)...")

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

    # 1. Качество (OpenCV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var() 
    contrast = gray.std() 
    brightness = gray.mean() 

    # 2. Текст (EasyOCR)
    small_img = cv2.resize(img, (256, 256))
    ocr_results = reader.readtext(small_img)
    
    has_text = 1 if len(ocr_results) > 0 else 0
    
    text_area = 0
    if has_text:
        for (bbox, text, prob) in ocr_results:
            (tl, tr, br, bl) = bbox
            width = np.linalg.norm(np.array(br) - np.array(bl))
            height = np.linalg.norm(np.array(tr) - np.array(br))
            text_area += width * height
    
    text_area_percent = (text_area / (256 * 256)) * 100

    results.append({
        'id': user_id,
        'sharpness': round(sharpness, 2),
        'contrast': round(contrast, 2),
        'brightness': round(brightness, 2),
        'has_text': has_text,
        'text_area_percent': round(text_area_percent, 2)
    })

df_features = pd.DataFrame(results)
df_features.to_csv(OUT_CSV, index=False)
print(f"\n✅ Готово! Данные сохранены в {OUT_CSV}")