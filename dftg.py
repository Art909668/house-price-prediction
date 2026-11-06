import matplotlib.pyplot as plt
import sympy as sp
import numpy as np

a1 = sp.Symbol('a1')
a2 = sp.Symbol('a2')
a3 = sp.Symbol('a3')
a4 = sp.Symbol('a4')
a5 = sp.Symbol('a5')
b = sp.Symbol('b')

x1 = np.array([
    2.5, 4.8, 3.93, 3.39, 1.62, 1.62, 1.23, 4.46, 3.4, 3.83,
    1.08, 4.88, 4.33, 1.85, 1.73, 1.73, 2.22, 3.1, 2.73, 2.16
])

# x2 = np.array([
#     24.98, 48.03, 39.28, 33.95, 16.24, 16.24, 12.32, 44.65, 34.04, 38.32,
#     10.82, 48.8, 43.3, 18.49, 17.27, 17.34, 22.17, 30.99, 27.28, 21.65
# ])

x3 = np.array([
    3.99, 5.31, 4.09, 3.59, 6.47, 4.77, 5.07, 3.58, 4.46, 5.11,
    3.85, 5.38, 4.4, 4.71, 4.4, 6.85, 4.99, 3.94, 5.82, 3.78
])

x4 = np.array([
    1, 1, 1, 1, 1, 1, 1, 0, 0, 1,
    1, 1, 1, 1, 1, 1, 1, 0, 1, 0
])

x5 = np.array([
    0.19, 0.44, 0.09, 0.79, 0.98, 0.63, 3.53, 0.88, 0.66, 1.56,
    0.3, 3.24, 0.15, 8.67, 2.96, 0.44, 0.01, 3.38, 2.45, 2.61
])

Y = np.array([
    6.97, 9.96, 8.72, 7.84, 7.16, 6.47, 5.18, 7.24, 7.09, 8.88,
    5.6, 9.5, 9.26, 4.18, 5.82, 8.03, 7.4, 5.87, 7.09, 4.92
])



























#
# X = np.array([np.ones(len(x1)), x1, x3, x4, x5]).T
#
# transposed_X = X.T
#
# w = np.linalg.inv(transposed_X @ X) @ transposed_X @ Y
#
# print(w)
#
#
#
# # Получаем предсказания модели
# Y_pred = X @ w
#
# # Расчет метрик по формулам
# ss_res = np.sum((Y - Y_pred) ** 2)          # Сумма квадратов остатков
# ss_tot = np.sum((Y - np.mean(Y)) ** 2)      # Общая сумма квадратов
# r2 = 1 - (ss_res / ss_tot)
#
# mae = np.mean(np.abs(Y - Y_pred))
# mse = np.mean((Y - Y_pred) ** 2)
# rmse = np.sqrt(mse)
#
# print(f"R^2: {r2:.4f}")
# print(f"MAE: {mae:.4f}")
# print(f"RMSE: {rmse:.4f}")
#











