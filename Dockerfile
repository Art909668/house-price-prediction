# Используем легковесный и стабильный образ Python
FROM python:3.11-slim

# Устанавливаем рабочую директорию внутри контейнера
WORKDIR /app

# Копируем файл зависимостей
COPY requirements.txt .

# Устанавливаем зависимости (без кэширования, чтобы уменьшить размер образа)
RUN pip install --no-cache-dir -r requirements.txt

# Копируем все файлы проекта (код сети, веса, app.py) в контейнер
COPY perceptron ./Ai

# Открываем порт 8000, который будет слушать FastAPI
EXPOSE 8000

# Запускаем сервер Uvicorn
# Предварительно убедитесь, что ваш файл с FastAPI называется app.py
# (если он называется work.py, замените app:app на work:app)
CMD ["uvicorn", "Ai.app:app", "--host", "0.0.0.0", "--port", "8000"]





