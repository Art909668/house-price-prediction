from pydantic import BaseModel


class Item(BaseModel):
    number1: float
    number2: float
    number3: float