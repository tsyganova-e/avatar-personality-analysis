import pandas as pd

# Загрузка данных
df = pd.read_csv("avatar_object_features.csv")

# Создаём группы (если ещё не созданы)
for col in ['faces_count', 'persons_count', 'animals_count', 'unique_classes']:
    group_col = col + '_group'
    if group_col not in df.columns:
        df[group_col] = pd.cut(df[col], bins=[-1, 0, 1, float('inf')], labels=['0', '1', '2+'])

features = ['faces_count', 'persons_count', 'animals_count', 'unique_classes']
bf_scales = ['BF1', 'BF2', 'BF3', 'BF4', 'BF5']

rows = []
for feat in features:
    group_col = feat + '_group'
    for group in ['0', '1', '2+']:
        subset = df[df[group_col] == group]
        means = subset[bf_scales].mean().round(2)
        row = {'Признак': feat, 'Группа': group}
        row.update(means.to_dict())
        rows.append(row)

means_df = pd.DataFrame(rows)
means_df = means_df[['Признак', 'Группа', 'BF1', 'BF2', 'BF3', 'BF4', 'BF5']]
print(means_df.to_string(index=False))

# Сохраняем для удобства
means_df.to_csv("group_means_full.csv", index=False)

# Создаём сводную таблицу для слайда: строки – шкалы, столбцы – (признак, группа)
pivot = means_df.pivot(index=None, columns=['Признак', 'Группа'], values=['BF1', 'BF2', 'BF3', 'BF4', 'BF5'])
# Переформатируем: строки – шкалы, столбцы – комбинации признак_группа
pivot_t = pivot.stack(level=0)  # необязательно, проще сохранить как есть и потом в Excel транспонировать
pivot_t.to_csv("group_means_pivot.csv")
print("\nСводная таблица сохранена в group_means_pivot.csv")