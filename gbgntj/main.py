#C:\Users\Администратор\.cache\kagglehub\competitions\house-prices-advanced-regression-techniques
import numpy as np
import pandas as pd
import os

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

file_path = r"C:\Users\Администратор\.cache\kagglehub\competitions\house-prices-advanced-regression-techniques"

train = pd.read_csv(os.path.join(file_path, 'train.csv'))
test = pd.read_csv(os.path.join(file_path, 'test.csv'))


train["GarageYrBlt"] = train["GarageYrBlt"].fillna(
    train["GarageYrBlt"].median()
)

train['LotFrontage'] = train['LotFrontage'].fillna(
    train['LotFrontage'].median()
)

train['MasVnrArea'] = train['MasVnrArea'].fillna(
    train['MasVnrArea'].median()
)

train['Electrical'] = train['Electrical'].fillna(
    train['Electrical'].mode()[0]
)

missing_columns = [
    'MasVnrType',
    'BsmtQual',
    'BsmtCond',
    'BsmtExposure',
    'BsmtFinType1',
    'BsmtFinType2',
    'FireplaceQu',
    'GarageFinish',
    'GarageType',
    'GarageQual',
    'GarageCond',
    'Fence',
    'MiscFeature',
    'Alley'
]

train[missing_columns] = train[missing_columns].fillna('Missing')

train.drop('Utilities', axis=1, inplace=True)
train.drop('PoolQC', axis=1, inplace=True)

train.to_csv(os.path.join(file_path, 'train_clean.csv'), index=False)




