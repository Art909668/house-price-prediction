from house_prediction.pipelines import pipe
from sklearn.model_selection import train_test_split
from house_prediction.functions import *
from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error,
    mean_absolute_percentage_error, r2_score,
    median_absolute_error, max_error,
    root_mean_squared_log_error
)
import pandas as pd
import joblib
import os


file_path = r"C:\Users\Администратор\.cache\kagglehub\competitions\house-prices-advanced-regression-techniques"
train = pd.read_csv(os.path.join(file_path, 'train.csv'))

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)


train_X = train.drop(columns=['SalePrice', 'Id'])
train_y = train['SalePrice']

outliers = train_X[(train_X['GrLivArea'] > 4000) & (train_y < 300000)].index
train_X = train_X.drop(outliers)
train_y = train_y.drop(outliers)

log_train_y = np.log1p(train_y)


X_train, X_test, y_train, y_test = train_test_split(
    train_X, log_train_y,
    test_size=0.2,
    random_state=42,
    shuffle=True,
)

pipe.fit(X_train, y_train)
joblib.dump(pipe, "house_price_pipeline.pkl")

prediction_log = pipe.predict(X_test)
predict = np.expm1(prediction_log)
actual = np.expm1(y_test)
errors_df = X_test.copy()

errors_df['actual'] = actual
errors_df['predict'] = predict
errors_df['abs_error'] = np.abs(actual - predict)

actual.to_csv(os.path.join(file_path, 'y_test.csv'), index=False)
pd.Series(predict).to_csv(os.path.join(file_path, 'predict.csv'), index=False)


top_errors = errors_df.nlargest(10, 'abs_error')
print(top_errors)
#LinearRegression:
# root_mean_squared_error: 18038.43787803993
# mean_absolute_error: 12207.723158222361
# median_absolute_error: 8405.795076838436
# mean_absolute_percentage_error: 7.116424769530427
# root_mean_squared_log_error: 0.09869264616387476
# r2_score: 0.9484752858600637
# max_error: 126206.02899630222
# Bias: -778.0018128531385


# RandomForest_model = RandomForestRegressor(
#     n_estimators=300,
#     max_depth=10,
#     min_samples_split=3,
#     min_samples_leaf=2,
#     random_state=42,
#     n_jobs=-1
# )
#
#
# root_mean_squared_error: 23590.53714460979
# mean_absolute_error: 16413.62491314174
# median_absolute_error: 10698.805998083059
# mean_absolute_percentage_error: 10.307609786330001
# root_mean_squared_log_error: 0.1454975055189644
# r2_score: 0.8992503781122181
# max_error: 112673.62618305063
# bias: -223.82572435918257
#
#
# GradientBoosting_model = GradientBoostingRegressor(
#     n_estimators=100,
#     learning_rate=0.05,
#     min_samples_split=3,
#     min_samples_leaf=2,
#     random_state=42,
#     max_depth=5,
# )
#
#
#
# root_mean_squared_error: 21212.972116467256
# mean_absolute_error: 14960.333829852905
# median_absolute_error: 10102.036976095194
# mean_absolute_percentage_error: 9.238833640658774
# root_mean_squared_log_error: 0.13229171810894197
# r2_score: 0.9185350476560493
# max_error: 96375.31248879866
# bias: 128.69939916494147


print(f'root_mean_squared_error: {root_mean_squared_error(actual, predict)}')
print(f'mean_absolute_error: {mean_absolute_error(actual, predict)}')
print(f'median_absolute_error: {median_absolute_error(actual, predict)}')
print(f'mean_absolute_percentage_error: {mean_absolute_percentage_error(actual, predict) * 100}')
print(f'root_mean_squared_log_error: {root_mean_squared_log_error(actual, predict)}')
print(f'r2_score: {r2_score(actual, predict)}')
print(f'max_error: {max_error(actual, predict)}')
print(f'bias: {np.mean(predict - actual)}')

