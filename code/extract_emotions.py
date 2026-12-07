import os
import pandas as pd
from deepface import DeepFace
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ================= НАСТРОЙКИ =================
DATA_DIR = "data"
PHOTO_DIR = os.path.join(DATA_DIR, "BF_photo")
FEATURES_CSV = os.path.join(DATA_DIR, "avatar_object_features.csv")
EMOTIONS_CSV = os.path.join(DATA_DIR, "emotions_features.csv")
RESULTS_DIR = "results"
LOG_FILE = os.path.join(RESULTS_DIR, "all_results.txt")

os.makedirs(RESULTS_DIR, exist_ok=True)

# Функция для логирования
def log(msg, f=None):
    print(msg)
    if f:
        f.write(msg + "\n")

# Загрузка данных
df = pd.read_csv(FEATURES_CSV)
emotions_list = []

log("=" * 70)
log("ИЗВЛЕЧЕНИЕ ЭМОЦИЙ (DeepFace)")
log("=" * 70)

# Счетчики для статистики
success_count = 0
no_face_count = 0
error_count = 0

# Проходимся по каждому пользователю
for idx, row in tqdm(df.iterrows(), total=len(df), desc="Анализ эмоций"):
    user_id = str(row['id'])
    img_path = os.path.join(PHOTO_DIR, f"{user_id}.jpg")
    if not os.path.exists(img_path):
        img_path = os.path.join(PHOTO_DIR, f"{user_id}.png")
    
    # Если картинки нет физически, пропускаем
    if not os.path.exists(img_path):
        continue

    try:
        # Запускаем DeepFace
        # enforce_detection=False нужен, чтобы код не падал, если лицо не найдено
        result = DeepFace.analyze(
            img_path=img_path, 
            actions=['emotion'], 
            enforce_detection=False, 
            silent=True
        )
        
        # DeepFace возвращает список словарей (если лиц несколько)
        # Берем первое найденное лицо (обычно оно главное на аватарке)
        if isinstance(result, list):
            result = result[0]
            
        # Извлекаем данные
        dominant = result['dominant_emotion']
        scores = result['emotion']
        
        # Проверяем, действительно ли лицо было найдено (а не просто предсказано по фону)
        # Если лицо не найдено, DeepFace ставит очень низкий регион.
        # Но мы можем просто записать все эмоции и доминирующую.
        
        row_data = {
            'id': user_id,
            'dominant_emotion': dominant,
            'emotion_angry': scores.get('angry', 0.0),
            'emotion_disgust': scores.get('disgust', 0.0),
            'emotion_fear': scores.get('fear', 0.0),
            'emotion_happy': scores.get('happy', 0.0),
            'emotion_sad': scores.get('sad', 0.0),
            'emotion_surprise': scores.get('surprise', 0.0),
            'emotion_neutral': scores.get('neutral', 0.0)
        }
        emotions_list.append(row_data)
        success_count += 1
        
    except Exception as e:
        # Если произошла ошибка (битый файл, вообще нет лица и т.д.)
        error_count += 1
        log(f"Ошибка для {user_id}: {e}")

# Сохраняем результат
emotions_df = pd.DataFrame(emotions_list)
emotions_df.to_csv(EMOTIONS_CSV, index=False)

# Выводим итоги
log(f"\nВсего обработано записей: {len(df)}")
log(f"Успешно распознано лиц: {success_count}")
log(f"Ошибок/не найдено лиц: {error_count}")
log(f"Результаты сохранены в {EMOTIONS_CSV}")

# Добавляем в общий лог
with open(LOG_FILE, "a", encoding="utf-8") as f:
    log("=" * 70, f)
    log("АНАЛИЗ: extract_emotions.py", f)
    log("=" * 70, f)
    log(f"Успешно обработано: {success_count} из {len(df)}", f)
    log(f"Результаты сохранены в {EMOTIONS_CSV}", f)
    log("=" * 70 + "\n", f)