from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler
import pandas as pd
import os

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
file_path = r"C:\Users\Администратор\.cache\kagglehub\competitions\house-prices-advanced-regression-techniques"

train = pd.read_csv(os.path.join(file_path, 'train_clean.csv'))



scaler_cols = [
    'LotFrontage',
    'LotArea'

]

num_cols = [
    'TotalSF',
    'GarageYrBlt',
    'WoodDeckSF',
    'OpenPorchSF',
    'EnclosedPorch',
    'YrSold',
    'MiscVal',
    '3SsnPorch',
    'GarageArea',
    'GrLivArea',
    '2ndFlrSF',
    '1stFlrSF',
    'TotalBsmtSF',
    'YearRemodAdd',
    'MasVnrArea',
    'BsmtFinSF1',
    'YearBuilt',
    'OverallQual',
    'OverallCond',
    'BsmtFinSF2',
    'BsmtUnfSF',
    'LowQualFinSF',
    'BsmtFullBath',
    'FullBath',
    'HalfBath',
    'BedroomAbvGr',
    'KitchenAbvGr',
    'TotRmsAbvGrd',
    'Fireplaces',
    'GarageCars',
    'ScreenPorch',
    'PoolArea',
    'MoSold'

]
#LotFrontage
nominal_cols = [
    'MSZoning',
    'Street',
    'Alley',
    'LandContour',
    'LotConfig',
    'Neighborhood',
    'Condition1',
    'Condition2',
    'BldgType',
    'HouseStyle',
    'RoofStyle',
    'RoofMatl',
    'Exterior1st',
    'Exterior2nd',
    'MasVnrType',
    'Foundation',
    'Heating',
    'CentralAir',
    'Electrical',
    'GarageType',
    'MiscFeature',
    'SaleType',
    'SaleCondition'
]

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

ordinal_categories = [
    ['IR3', 'IR2', 'IR1', 'Reg'],                  # LotShape
    ['Gtl', 'Mod', 'Sev'],                         # LandSlope
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],                # ExterQual
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],                # ExterCond
    ['Missing', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],     # BsmtQual
    ['Missing', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],     # BsmtCond
    ['No', 'Mn', 'Av', 'Gd'],                      # BsmtExposure
    ['Missing', 'Unf', 'LwQ', 'Rec', 'BLQ', 'ALQ', 'GLQ'], # BsmtFinType1
    ['Missing', 'Unf', 'LwQ', 'Rec', 'BLQ', 'ALQ', 'GLQ'], # BsmtFinType2
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],                # HeatingQC
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],                # KitchenQual
    ['Sev', 'Maj2', 'Maj1', 'Mod', 'Min2', 'Min1', 'Typ'], # Functional
    ['Missing', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],     # FireplaceQu
    ['Unf', 'RFn', 'Fin'],                         # GarageFinish
    ['Missing', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],     # GarageQual
    ['Missing', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],     # GarageCond
    ['N', 'P', 'Y'],                               # PavedDrive
    ['Missing', 'MnWw', 'GdWo', 'MnPrv', 'GdPrv'], # Fence
    [20, 30, 40, 50, 60, 70, 80, 90, 120, 160, 190]#MSSubClass

]

for i in nominal_cols:
    categories  = train[i].value_counts()
    rare_cats = categories[categories < int(0.01 * len(train))].index
    train.loc[train[i].isin(rare_cats), i] = 'Rare'


train['BsmtHalfBath'] = (train['BsmtHalfBath'] > 0).astype(int)
train['KitchenAbvGr'] = (train['KitchenAbvGr'] >= 2).astype(int)
train['HasPool'] = (train['PoolArea'] > 0).astype(int)


train['TotalSF'] = (
    train['TotalBsmtSF'] +
    train['GrLivArea']
)


outlier_indices = set()

for i in num_cols:

    mean = train[i].mean()
    std = train[i].std()

    lower = mean - 3*std
    upper = mean + 3*std

    outlier_indices.update(train[i][(train[i] > upper) | (train[i] < lower)].index)

train = train.drop(index=list(outlier_indices)).reset_index(drop=True)


preprocessor = ColumnTransformer(
    transformers=[
        ('nominal', OneHotEncoder(handle_unknown='ignore'), nominal_cols),
        ('ordinal', OrdinalEncoder(categories=ordinal_categories, unknown_value=-1, handle_unknown='use_encoded_value'), ordinal_cols),
        ('num', StandardScaler(), num_cols),
        ('scaler', RobustScaler(), scaler_cols)
    ],
    remainder='passthrough'
)

X = train.drop(columns=['SalePrice', 'Id'])
y = train['SalePrice']

train_transformed = preprocessor.fit_transform(X)

feature_names = preprocessor.get_feature_names_out()

train_transformed = pd.DataFrame(
    train_transformed,
    columns=feature_names,
    index=X.index
)

train_transformed.to_csv(os.path.join(file_path, 'train_transformed_2.csv'), index=False)


print(train_transformed.head(20))
































