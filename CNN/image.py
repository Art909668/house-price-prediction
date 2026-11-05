import os
import numpy as np
from PIL import Image

def get_image(path):
    matrix = None
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            with Image.open(path) as img:
                print(img.size)
                matrix = np.array(img) / 255.0
                matrix = np.expand_dims(matrix, axis=0)
        except Exception as e:
            print(f"Не удалось прочитать картинку. Ошибка: {e}")
    else:
        print("Файл пуст или не существует.")
    return matrix




