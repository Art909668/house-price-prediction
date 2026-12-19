import pandas as pd
import numpy as np
import os

file_path = r"C:\Users\Администратор\.cache\kagglehub\competitions\house-prices-advanced-regression-techniques"
predict = pd.read_csv(os.path.join(file_path, 'predict.csv')).squeeze()
train_y = pd.read_csv(os.path.join(file_path, 'y_test.csv')).squeeze()

predict_qcut = pd.qcut(train_y, 5)

predict_qcut_dict = predict_qcut.groupby(predict_qcut, observed=False).groups
print(predict_qcut.value_counts())
for ind, val in predict_qcut_dict.items():
    print(ind)
    mae = np.abs(predict[val] - train_y[val]).mean()
    normalized_mae = mae / train_y.mean()
    print(f'normalized_mae: {normalized_mae}')
    print(f'Bias: {np.mean(predict[val] - train_y[val])}')



