from Ai.perceptron.AI import *
import numpy as np

X = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
    [10, 11, 12],
    [4, 2, 1],
    [5, 2, 7],
    [7, 2, 4]
])

Y = np.array([[6], [15], [24], [33], [7], [14], [13]])

def study():

    nn = NeuralNetwork()

    #nn.add(DenseLayer(in_vector_size=3, neuron_number=2))
    nn.add(DenseLayer(in_vector_size=3, neuron_number=1))

    epochs = 20000

    print("Начало обучения...")
    prediction = nn.forward(X)
    print(prediction, Y)

    for epoch in range(epochs):
        is_logging_epoch = (epoch % 1000 == 0)
        prediction = nn.forward(X)
        error = loss_function_derivative(prediction, Y)
        #print('error', error)
        nn.backward(error)

        if is_logging_epoch:
            print(f'Эпоха {epoch}, ошибка {np.sum(loss_function(prediction, Y))/len(prediction):.4f}')

            if np.sum(loss_function(prediction, Y))/len(prediction) <= 0.00001:
                print(f'Эпоха {epoch // 1000}')
                break


    print("\nОбучение завершено!\nПроверка результатов:")
    print(f"Вход: {X} -> Предсказание: {nn.forward(X)} (Ожидалось: {Y})")
    for i in nn.layers:
        print(i.weights, i.bias)

    return nn

study()