
import numpy as np


class LinearRegressionScratch:

    def __init__(self, learning_rate=0.05, iterations=10000):
        self.learning_rate = learning_rate
        self.iterations = iterations

        self.theta = None
        self.cost_history = []

    # 1. Hypothesis function
    def hypothesis(self, X):
        return X @ self.theta

    # 2. Mean Squared Error cost function
    def compute_cost(self, X, y):
        predictions = self.hypothesis(X)

        errors = predictions - y

        cost = np.mean(errors ** 2)

        return cost

    # 3. Train model using Gradient Descent
    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        # Support both single and multiple features
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        # Add intercept column
        m = X.shape[0]
        X = np.c_[np.ones((m, 1)), X]

        # Initialize parameters
        self.theta = np.zeros(X.shape[1])

        self.cost_history = []

        # Gradient Descent
        for i in range(self.iterations):

            # Calculate predictions
            predictions = self.hypothesis(X)

            # Calculate errors
            errors = predictions - y

            # Calculate gradients
            gradients = (2 / m) * (X.T @ errors)

            # Update parameters
            self.theta -= self.learning_rate * gradients

            # Calculate and store cost
            cost = self.compute_cost(X, y)

            self.cost_history.append(cost)

        return self

    # 4. Predict values
    def predict(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        m = X.shape[0]

        # Add intercept column
        X = np.c_[np.ones((m, 1)), X]

        return self.hypothesis(X)
