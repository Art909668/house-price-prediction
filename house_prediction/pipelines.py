from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler, FunctionTransformer
from house_prediction.functions import *
from house_prediction.lists import *
import numpy as np


ordinal_pipeline = SklearnPipeline([
    ('imputer', SimpleImputer(
        strategy='constant',
        fill_value='Missing'
    )),
    ('encoder', OrdinalEncoder(
        categories=ordinal_categories,
        unknown_value=-1,
        handle_unknown='use_encoded_value'
    )),
    ('after_encoder', StandardScaler())
])

missing_pipeline = SklearnPipeline([
    ('imputer', SimpleImputer(
        strategy='constant',
        fill_value='Missing'
    )),
])

mode_pipeline = SklearnPipeline([
    ('imputer', SimpleImputer(
        strategy='most_frequent'
    )),
])

nominal_preprocessor = ColumnTransformer([
    ('missing', missing_pipeline, missing_nominal_cols),
    ('mode', mode_pipeline, mode_nominal_cols)
],
    verbose_feature_names_out=False
)

grouper_preprocessor = SklearnPipeline([
    (
        'LotConfig_grouper',
        RareCategoryGrouper(
            old_categories=['FR3', 'FR2'],
            new_category='FR',
            column_name='LotConfig'
        )
    ),

    (
        'Neighborhood_grouper',
        RareNeighborhoodGrouper(
            name_groups=neighborhood_labels,
            column_name='Neighborhood'
        )
    ),

    (
        'Condition1_RR_grouper',
        RareCategoryGrouper(
            old_categories=['RRAn', 'RRAe', 'RRNn', 'RRNe'],
            new_category='RR',
            column_name='Condition1'
        )
    ),

    (
        'Condition1_Pos_grouper',
        RareCategoryGrouper(
            old_categories=['PosN', 'PosA'],
            new_category='Pos',
            column_name='Condition1'
        )
    ),

    (
        'HouseStyle_1.5_grouper',
        RareCategoryGrouper(
            old_categories=['1.5Unf', '1.5Fin'],
            new_category='1.5Story',
            column_name='HouseStyle'
        )
    ),

    (
        'HouseStyle_2.5_grouper',
        RareCategoryGrouper(
            old_categories=['2.5Unf', '2.5Fin', '2Story'],
            new_category='2+Story',
            column_name='HouseStyle'
        )
    ),

    (
        'RoofStyle_grouper',
        FillOtherValues(fill_nominal_other_cols)
    ),

    ('group_1_story', RareCategoryGrouper(
        old_categories=[20, 30, 40],
        new_category='1-STORY',
        column_name='MSSubClass'
    )),

    ('group_1_5_story', RareCategoryGrouper(
        old_categories=[45, 50],
        new_category='1.5-STORY',
        column_name='MSSubClass'
    )),

    ('group_2_story', RareCategoryGrouper(
        old_categories=[60, 70],
        new_category='2-STORY',
        column_name='MSSubClass'
    )),

    ('group_2_5_story', RareCategoryGrouper(
        old_categories=[75],
        new_category='2.5-STORY',
        column_name='MSSubClass'
    )),

    ('group_split_level', RareCategoryGrouper(
        old_categories=[80, 85],
        new_category='SPLIT-LEVEL',
        column_name='MSSubClass'
    )),

    ('group_multi_family', RareCategoryGrouper(
        old_categories=[90, 190],
        new_category='MULTI-FAMILY',
        column_name='MSSubClass'
    )),

    ('group_pud', RareCategoryGrouper(
        old_categories=[120, 150, 160, 180],
        new_category='PUD',
        column_name='MSSubClass'
    ))

])

nominal_pipeline = SklearnPipeline([
    ('nominal', nominal_preprocessor),
    ('grouper', grouper_preprocessor),
    ('encoder', OneHotEncoder(
        handle_unknown='ignore',
        drop='first',
        sparse_output=False
    ))
])

log_transformer = FunctionTransformer(
    np.log1p,
    feature_names_out='one-to-one'
)

scaler_pipeline = SklearnPipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('loging', log_transformer),
    ('scaler', RobustScaler())
])

continuous_pipeline = SklearnPipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
    ('encoder', StandardScaler())
])

month_transformer = FunctionTransformer(
    encode_cyclical_feature,
    kw_args={
        'max_number_of_features': 12,
        'column_name': 'MoSold'
    }
)

first_clean_data_preprocessor = ColumnTransformer(
    transformers=[
        ('fill_zero', SimpleImputer(strategy='constant', fill_value=0), fill_zero_columns)
    ],
    remainder='passthrough',
    verbose_feature_names_out=False
)

create_new_columns_transformer = SklearnPipeline([

    ('binarization_garage', FunctionTransformer(have_garage)),
    ('fill_zeros_garage', first_clean_data_preprocessor),

    ('sum_columns_sf', SumColumns(
        name_new_column='TotalSF',
        cols_for_create_new=['TotalBsmtSF', '1stFlrSF', '2ndFlrSF']
    )),

    ('sum_columns_porch_sf', SumColumns(
    name_new_column="TotalPorchSF",
    cols_for_create_new=['OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch']
    )),

    ('sum_columns_bath_sf', SumColumns(
        name_new_column="TotalBath",
        cols_for_create_new=['FullBath', 'HalfBath', 'BsmtFullBath', 'BsmtHalfBath'],
        k=[1, 0.5, 1, 0.5]
    )),

    ('create_new_age_columns', AgeTransformer(
        name_columns_sold_year=[
            'YrSold',
            'YrSold',
            'YrSold'
        ],
        name_columns_build_year=[
            'GarageYrBlt',
            'YearBuilt',
            'YearRemodAdd'
        ],
        name_new_columns=[
            'GarageAge',
            'HouseAge',
            'RepairsAge'
        ]
    )),
    ('binarization_renovated', FunctionTransformer(was_renovated))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('ordinal', ordinal_pipeline, ordinal_cols),
        ('nominal', nominal_pipeline, missing_nominal_cols + mode_nominal_cols),
        ('binarization', BinarizationColumns(
            condition=binarization_condition, value=binarization_value,
            name_new_columns=binarization_name_new_columns
        ), binarization_cols),
        ('continuous', continuous_pipeline, continuous_cols),
        ('scaler', scaler_pipeline, scaler_cols),
        ('transform_month', month_transformer, ['MoSold'])
    ],
    remainder='passthrough',
    verbose_feature_names_out=False
)


RandomForest_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=10,
    min_samples_split=3,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

GradientBoosting_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.05,
    min_samples_split=3,
    min_samples_leaf=2,
    random_state=42,
    max_depth=5,
)


pipe = SklearnPipeline([
    ("create_new_columns", create_new_columns_transformer),
    ('preprocessor', preprocessor),
    ("drop_cols", FunctionTransformer(drop_cols)),
    ("model", GradientBoosting_model),
])

pipe.set_output(transform="pandas")
