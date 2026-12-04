from sklearn.preprocessing import OneHotEncoder
import pandas as pd
import os

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
file_path = r"C:\Users\Администратор\.cache\kagglehub\competitions\house-prices-advanced-regression-techniques"

train = pd.read_csv(os.path.join(file_path, 'train.csv'))


print(train.select_dtypes(include='number'))




