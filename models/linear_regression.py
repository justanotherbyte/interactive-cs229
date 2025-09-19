import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class LinearRegression:
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

        self._state = {}

    def _hypothesis(self, x: np.ndarray, theta: np.ndarray):
        return np.dot(x, theta)

    def fit(self):
        X, y = self.X, self.y
        learning_rate = 0.0001

        n_examples, n_features = self.X.shape
        theta = np.random.rand(n_features+1)
        converged = False

        # augment X to include 1 multiplier for bias term
        ones = np.ones((n_examples, 1))
        X = np.hstack((X, ones))

        h = self._hypothesis
        while not converged:
            print(theta)
            summation = sum((y_i - h(x_i, theta))*x_i for x_i, y_i in zip(X, y))

            new_theta = theta + (learning_rate * summation)
            converged = np.array_equal(new_theta, theta)
            theta = new_theta

        self._state["params"] = theta

    def predict(self, X: np.ndarray):
        theta = self._state["params"]
        aX = np.array([*X, 1])
        result = np.dot(aX, theta)
        return result
    
df = pd.read_csv("datasets/Salary_dataset.csv")
df = df.sample(frac=1)
X, y = df[["YearsExperience"]], df["Salary"]
# X_train, y_train, X_test, y_test = X[:25], y[:25], X[5:], y[5:]

model = LinearRegression(X.to_numpy(), y.to_numpy())
model.fit()

plt.scatter(X, y)
plt.plot(X, [model.predict(x) for x in X.to_numpy()], color="red")
plt.title("Salary Expectations")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")

print(model.predict(np.array([5.0])))