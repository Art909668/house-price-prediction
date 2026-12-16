
import pandas as pd
import os
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

file_path = r"C:\Users\Администратор\.cache\kagglehub\competitions\house-prices-advanced-regression-techniques"

train_5 = pd.read_csv(os.path.join(file_path, 'train_transformed_5.csv'))
train_6 = pd.read_csv(os.path.join(file_path, 'train_transformed_6.csv'))
train_7 = pd.read_csv(os.path.join(file_path, 'train_transformed_7.csv'))

print(train_7.head())


