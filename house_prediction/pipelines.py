from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler, FunctionTransformer
from house_prediction.functions import *
from house_prediction.lists import *
import numpy as np


ordinal_pipeline = Pipeline([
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

missing_pipeline = Pipeline([
    ('imputer', SimpleImputer(
        strategy='constant',
        fill_value='Missing'
    )),
])

mode_pipeline = Pipeline([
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

grouper_preprocessor = Pipeline([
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

nominal_pipeline = Pipeline([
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

scaler_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('loging', log_transformer),
    ('scaler', RobustScaler())
])

continuous_pipeline = Pipeline([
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

create_new_columns_transformer = Pipeline([

    ('binarization_garage', FunctionTransformer(have_garage)),
    ('fill_zeros_garage', first_clean_data_preprocessor),

    ('sum_columns', SumColumns(
        name_new_column='TotalSF',
        cols_for_create_new=['TotalBsmtSF', '1stFlrSF', '2ndFlrSF']
    )

    ),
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

drop_cols_transformer = FunctionTransformer(
    lambda X: X.drop(columns=cols_to_drop)
)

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


pipe = Pipeline([
    ("create_new_columns", create_new_columns_transformer),
    ('preprocessor', preprocessor),
    ("drop_cols", drop_cols_transformer),
])
pipe.set_output(transform="pandas")
