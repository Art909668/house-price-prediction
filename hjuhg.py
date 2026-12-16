import os
import pandas as pd

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
file_path = r'C:\Users\Администратор\.cache\kagglehub\competitions\house-prices-advanced-regression-techniques'

test = pd.read_csv(os.path.join(file_path, 'test.csv'))
train_2 = pd.read_csv(os.path.join(file_path, 'train_transformed_2.csv'))
train_3 = pd.read_csv(os.path.join(file_path, 'train_transformed_5.csv'))

# Проверка train_3 на почти константные столбцы (порог 99%)
threshold = 0.95
quasi_constant_cols = []

for col in train_3.columns:
    # Не проверяем целевую переменную и ID
    if col in ['Id', 'SalePrice']:
        continue

    top_freq = train_3[col].value_counts(normalize=True, dropna=False).iloc[0]

    if top_freq >= threshold:
        top_val = train_3[col].value_counts(dropna=False).index[0]
        quasi_constant_cols.append(col)
        print(
            f"Столбец '{col}': {top_freq:.2%} значений равны '{top_val}'"
        )

print(
    f'\nВсего найдено {len(quasi_constant_cols)} столбцов:',
    quasi_constant_cols,
)







