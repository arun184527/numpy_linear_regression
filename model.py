import numpy as np

class LinearRegression:
    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        self.theta = np.zeros(X.shape[1])

        for _ in range(self.epochs):
            predictions = X @ self.theta
            errors = predictions - y

            gradients = (1 / len(y)) * (X.T @ errors)
            self.theta -= self.lr * gradients

    def predict(self, X):
        return X @ self.theta