import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class LocallyWeightedRegression:
    def __init__(self, X: np.ndarray, y: np.ndarray, tau=0.5):
        self.X = X
        self.y = y
        self.tau = tau

        self._state = {}

    def _hypothesis(self, x: np.ndarray, theta: np.ndarray):
        return np.dot(x, theta)
    
    def _weight(self, x_i: np.ndarray, x: np.ndarray):
        numerator = np.dot(-x_i+x, x_i-x)
        denominator = 2*(self.tau ** 2)

        return np.exp(numerator/denominator)

    def fit(self, x: np.ndarray):
        X, y = self.X, self.y
        learning_rate = 0.0001

        n_examples, n_features = self.X.shape
        theta = np.random.rand(n_features+1, 1)
        converged = False

        # augment X to include 1 multiplier for bias term
        ones = np.ones((n_examples, 1))
        X = np.hstack((X, ones))

        h = self._hypothesis
        w = self._weight
        while not converged:
            summation = sum(w(x_i, x)*(y_i - h(x_i, theta))*x_i for x_i, y_i in zip(X, y))

            new_theta = theta + (2*learning_rate * summation)
            converged = np.array_equal(new_theta, theta)
            theta = new_theta

        self._state["params"] = theta

    def predict(self, X: np.ndarray):
        aX = np.array([*X, 1])
        self.fit(aX)
        theta = self._state["params"]
        result = np.dot(aX, theta[0])
        return result
    
df = pd.read_csv("datasets/Salary_dataset.csv")
df = df.sample(frac=1)
X, y = df[["YearsExperience"]], df["Salary"]
X_train, y_train, X_test, y_test = X[:25], y[:25], X[5:], y[5:]

model = LocallyWeightedRegression(X_train.to_numpy(), y_train.to_numpy())

plt.scatter(X, y)
predicted = [model.predict(x) for x in X.to_numpy()]
plt.scatter(X, [model.predict(x) for x in X.to_numpy()], color="red")
plt.title("Salary Expectations")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")

plt.show()