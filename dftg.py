
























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











