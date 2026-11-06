from Ai.perceptron.Items import Item
from Ai.perceptron.work import study
from fastapi import FastAPI
import numpy as np


app = FastAPI()
nn = study()

@app.post('/')
def get(item: Item):
    item_dict = item.model_dump()
    values_np_list = np.array([list(item_dict.values())])
    prediction = nn.forward(values_np_list)
    return {'prediction': prediction[0][0]}





