"""Read and validate the privately held research inputs."""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SCALES = [f"BF{i}" for i in range(1, 6)]
COUNTS = ["faces_count", "persons_count", "animals_count", "unique_classes"]
CATALOG_FEATURES = ["chromatic_fraction", "median_luma", "luma_spread", "ocr_lines"]
MANUAL_FEATURES = ["faces_manual", "persons_manual", "animals_manual",
                   "torso", "wrist", "smile", "text", "outdoor"]
USER = "vk_id_anon"


def read_csv(path, required=()):
    path = Path(path)
    frame = pd.read_csv(path, dtype={"id": "int64"})
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: отсутствуют столбцы {sorted(missing)}")
    if "id" in frame and (frame.id.isna().any() or frame.id.duplicated().any()):
        raise ValueError(f"{path.name}: повтор или пропуск идентификатора снимка")
    return frame


def validate_counts(frame, columns, allow_missing=False):
    for column in columns:
        values = pd.to_numeric(frame[column], errors="raise")
        if not allow_missing and values.isna().any():
            raise ValueError(f"{column}: отсутствуют значения")
        valid = values.dropna()
        if not np.isfinite(valid).all() or (valid < 0).any() or (valid % 1 != 0).any():
            raise ValueError(f"{column}: ожидались неотрицательные целые числа")
        frame[column] = values if allow_missing else values.astype("int64")


def load_base(data_dir):
    scores = read_csv(data_dir / "st-data-bf-anon.csv", ["id", USER, *SCALES])
    objects = read_csv(data_dir / "avatar_object_features.csv",
                       ["id", *SCALES, *COUNTS, "all_objects"])
    if set(scores.id) != set(objects.id):
        raise ValueError("ID в таблицах 5PFQ и объектов не совпадают")
    if scores[[USER, *SCALES]].isna().any().any():
        raise ValueError("В исходной таблице пропущен аккаунт или балл 5PFQ")
    for scale in SCALES:
        scores[scale] = pd.to_numeric(scores[scale], errors="raise")
        objects[scale] = pd.to_numeric(objects[scale], errors="raise")
    if not np.isfinite(scores[SCALES].to_numpy()).all():
        raise ValueError("Неконечный балл 5PFQ")
    aligned = objects.set_index("id").loc[scores.id, SCALES].to_numpy()
    if not np.array_equal(aligned, scores[SCALES].to_numpy()):
        raise ValueError("Баллы 5PFQ различаются между таблицами")
    if scores.groupby(USER)[SCALES].nunique().gt(1).any().any():
        raise ValueError("Баллы 5PFQ различаются между фото одного аккаунта")
    validate_counts(objects, COUNTS)
    return objects.merge(scores[["id", USER]], on="id", validate="one_to_one")


def load_manual(data_dir, base):
    main = read_csv(data_dir / "manual_main_200.csv", ["id", *MANUAL_FEATURES])
    pilot = read_csv(data_dir / "manual_pilot_20.csv", ["id"])
    shuffled = np.random.default_rng(2026).permutation(sorted(base.id))
    if set(pilot.id) != set(shuffled[:20]) or set(main.id) != set(shuffled[20:220]):
        raise ValueError("Состав ручной и пилотной выборок не совпадает с протоколом")
    validate_counts(main, MANUAL_FEATURES[:3], allow_missing=True)
    for name in MANUAL_FEATURES[3:]:
        if not main[name].dropna().isin([0, 1]).all():
            raise ValueError(f"{name}: ожидались 0, 1 или пропуск")
    return main[["id", *MANUAL_FEATURES]].merge(base, on="id", validate="one_to_one")


def map_count(value, key):
    # Отсутствие ключа в MAP не означает отсутствия объекта.
    return value.get(key, np.nan) if isinstance(value, dict) else np.nan


def load_catalog(path, base):
    with duckdb.connect(str(path), read_only=True,
                        config={"enable_external_access": False}) as connection:
        frame = connection.sql("""
            SELECT small_file, pixel_status, previous_annotation_status,
                   is_duplicate, is_bf_priority, entities, entity_presence,
                   ocr_lines, chromatic_fraction, median_luma, luma_spread
            FROM catalog
        """).df()
    ids = frame.small_file.str.extract(r"^(\d+)\.[^.]+$", expand=False)
    if ids.isna().any():
        raise ValueError("Не удалось извлечь ID из имени файла каталога")
    frame["id"] = ids.astype("int64")
    if frame.id.duplicated().any() or not set(frame.id).issubset(base.id):
        raise ValueError("В каталоге повторяются ID или есть неизвестные фото")
    if not frame.is_bf_priority.fillna(False).all():
        raise ValueError("Каталог содержит записи вне выборки BF")
    for key in ["faces", "people_total"]:
        frame[key + "_db"] = frame.entities.map(lambda value: map_count(value, key))
        frame[key + "_presence"] = frame.entity_presence.map(lambda value: map_count(value, key))
    validate_counts(frame, ["faces_db", "people_total_db", "ocr_lines"], allow_missing=True)
    for name in CATALOG_FEATURES:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
        if not np.isfinite(frame[name].dropna()).all():
            raise ValueError(f"{name}: неконечное значение")
    return frame.drop(columns=["entities", "entity_presence", "small_file"]).merge(
        base, on="id", validate="one_to_one")
