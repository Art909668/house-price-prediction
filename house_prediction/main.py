from house_prediction.pipelines import pipe
from house_prediction.functions import *
import pandas as pd
import os


file_path = r"C:\Users\Администратор\.cache\kagglehub\competitions\house-prices-advanced-regression-techniques"
train = pd.read_csv(os.path.join(file_path, 'train.csv'))
test = pd.read_csv(os.path.join(file_path, 'test.csv'))

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


train_X = train.drop(columns=['SalePrice', 'Id'])
train_y = np.log1p(train['SalePrice'])

test_X = test.drop(columns=['Id'])

pipe.fit(train_X, train_y)


X_train_transformed = pipe.transform(train_X)

X_test_transformed = pipe.transform(test_X)

X_train_transformed.to_csv(
    os.path.join(file_path, 'train_transformed.csv'),
    index=False
)


X_test_transformed.to_csv(
    os.path.join(file_path, 'test_transformed.csv'),
    index=False
)


pd.Series(train_y).to_csv(
    os.path.join(file_path, 'train_y.csv'),
    index=False
)
















