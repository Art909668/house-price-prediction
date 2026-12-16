"""
Ordinal
"""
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
    'Fence'
]


"""
Nominal
"""
mode_nominal_cols = [
    'MSZoning',
    'Electrical',
    'MSSubClass',
    'LotConfig'
]

missing_nominal_cols = [
    'Alley',
    'LandContour',
    'MasVnrType',
    'Neighborhood',
    'Condition1',
    'BldgType',
    'HouseStyle',
    'RoofStyle',
    'RoofMatl',
    'Exterior1st',
    'Exterior2nd',
    'Foundation',
    'Heating',
    'CentralAir',
    'GarageType',
    'MiscFeature',
    'SaleType',
    'SaleCondition'
]
"""
Numerical
"""

binarization_cols = [
    'BsmtHalfBath',
    'KitchenAbvGr',
    'PoolArea'
]

scaler_cols = [
    'LotFrontage',
    'LotArea',
    'MiscVal',
    '3SsnPorch',
    'LowQualFinSF',
    'BsmtFinSF2',
    'ScreenPorch',
    'EnclosedPorch',
    'MasVnrArea',
    'OpenPorchSF'
]

continuous_cols = [
    'TotalSF',
    'WoodDeckSF',
    'GarageArea',
    'GrLivArea',
    '2ndFlrSF',
    '1stFlrSF',
    'TotalBsmtSF',
    'BsmtFinSF1',
    'BsmtUnfSF',
    'HouseAge',
    'YrSold',
    'GarageAge',
    'RepairsAge',
    'GarageCars',
    'TotRmsAbvGrd',
    'BedroomAbvGr',
    'OverallQual',
    'OverallCond'
]

fill_zero_columns = [
    'GarageYrBlt', 'MasVnrArea'
]

cols_to_drop = [
    'Utilities', 'PoolQC', 'Condition2', 'Street',
    'GarageYrBlt', 'YearBuilt', 'YearRemodAdd', 'MoSold',
    'GarageType_Missing'
]

neighborhood_labels = [
    'low_rare_district',
    'mid_rare_district',
    'rich_rare_district'
]

fill_nominal_other_cols = [
    'RoofStyle',
    'RoofMatl',
    'Exterior1st',
    'Exterior2nd',
    'Foundation',
    'Heating',
    'GarageType',
    'MiscFeature',
    'SaleType',
    'SaleCondition',
    'Electrical',
]

ordinal_categories = [
    ['IR3', 'IR2', 'IR1', 'Reg'],                  # LotShape
    ['Gtl', 'Mod', 'Sev'],                         # LandSlope
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],                # ExterQual
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],                # ExterCond
    ['Missing', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],     # BsmtQual
    ['Missing', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],     # BsmtCond
    ['Missing', 'No', 'Mn', 'Av', 'Gd'],           # BsmtExposure
    ['Missing', 'Unf', 'LwQ', 'Rec', 'BLQ', 'ALQ', 'GLQ'], # BsmtFinType1
    ['Missing', 'Unf', 'LwQ', 'Rec', 'BLQ', 'ALQ', 'GLQ'], # BsmtFinType2
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],                # HeatingQC
    ['Po', 'Fa', 'TA', 'Gd', 'Ex'],                # KitchenQual
    ['Sev', 'Maj2', 'Maj1', 'Mod', 'Min2', 'Min1', 'Typ'], # Functional
    ['Missing', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],     # FireplaceQu
    ['Missing', 'Unf', 'RFn', 'Fin'],              # GarageFinish
    ['Missing', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],     # GarageQual
    ['Missing', 'Po', 'Fa', 'TA', 'Gd', 'Ex'],     # GarageCond
    ['N', 'P', 'Y'],                               # PavedDrive
    ['Missing', 'MnWw', 'GdWo', 'MnPrv', 'GdPrv'], # Fence
]


binarization_condition = [
    '>',
    '>',
    '>'
]

binarization_value = [
    0,
    1,
    0
]

binarization_name_new_columns = [
    'HaveBsmtHalfBath',
    'SeveralKitchenAbvGr',
    'HavePool'
]

comparison_operators = [
    "==", "!=", ">", "<", ">=", "<=", "in", "not in"
]

ops = {
    "==": lambda s, v: s == v,
    "!=": lambda s, v: s != v,
    ">": lambda s, v: s > v,
    "<": lambda s, v: s < v,
    ">=": lambda s, v: s >= v,
    "<=": lambda s, v: s <= v,
    "in": lambda s, v: s.isin(v),
    "not in": lambda s, v: ~s.isin(v),
}

#MoSold
