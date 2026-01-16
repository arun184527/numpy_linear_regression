import matplotlib.pyplot as plt
from data import X, y
from train import predictions

plt.plot(y, label="Actual", marker='o')
plt.plot(predictions, label="Predicted", marker='x')
plt.legend()
plt.title("House Price Prediction")
plt.show()