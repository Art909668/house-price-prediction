from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler
import pandas as pd
import os

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
file_path = r"C:\Users\Администратор\.cache\kagglehub\competitions\house-prices-advanced-regression-techniques"

train = pd.read_csv(os.path.join(file_path, 'train_clean.csv'))












outlier_indices = set()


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

train_transformed.to_csv(os.path.join(file_path, 'train_transformed_3.csv'), index=False)


print(train_transformed.head(20))
































