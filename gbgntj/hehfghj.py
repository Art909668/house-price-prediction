from pygments.lexer import include
from sklearn.preprocessing import OneHotEncoder
import pandas as pd
import os

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
file_path = r"C:\Users\Администратор\.cache\kagglehub\competitions\house-prices-advanced-regression-techniques"

train = pd.read_csv(os.path.join(file_path, 'train.csv'))

NUM = int(0.01 * len(train))

ordinal_cols = [
    'LotShape',
    'LandSlope',
    'ExterQual',
    'ExterCond',
    'BsmtQual',
    'BsmtCond',
    'BsmtExposure',
    'BsmtFinType1',
    'BsmtFinType2',
    'HeatingQC',
    'KitchenQual',
    'Functional',
    'FireplaceQu',
    'GarageFinish',
    'GarageQual',
    'GarageCond',
    'PavedDrive',
    'Fence',
    'MSSubClass'
]

dict_rare_values = {}

for col in ordinal_cols:
    ser = train[col].value_counts()
    rare_list = ser[ser <= NUM].index.tolist()
    if rare_list:
        dict_rare_values[col] = rare_list





print(dict_rare_values)