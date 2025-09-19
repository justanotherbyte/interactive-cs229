# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "matplotlib==3.10.6",
#     "numpy==2.2.6",
#     "pandas==2.3.2",
# ]
# ///

import marimo

__generated_with = "0.15.5"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md("# Linear Regression")
    return (mo,)


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    return np, pd, plt


@app.cell
def _(mo, np):
    LEARNING_RATE = mo.ui.slider(steps=np.linspace(0, 0.0001, num=100_000), show_value=True, label="Learning Rate")
    LEARNING_RATE
    return (LEARNING_RATE,)


@app.cell
def _(LEARNING_RATE, np):
    class LinearRegression:
        def __init__(self, X: np.ndarray, y: np.ndarray):
            self.X = X
            self.y = y

            self._state = {}

        def _hypothesis(self, x: np.ndarray, theta: np.ndarray):
            return np.dot(x, theta)


        def fit(self):
            X, y = self.X, self.y
            learning_rate = LEARNING_RATE.value

            n_examples, n_features = self.X.shape
            theta = np.random.rand(n_features+1, 1)
            converged = False

            # augment X to include 1 multiplier for bias term
            ones = np.ones((n_examples, 1))
            X = np.hstack((X, ones))

            h = self._hypothesis
            while not converged:
                summation = sum((y_i - h(x_i, theta))*x_i for x_i, y_i in zip(X, y))

                new_theta = theta + (learning_rate * summation)
                converged = np.array_equal(new_theta, theta)
                theta = new_theta

            self._state["params"] = theta

        def predict(self, X: np.ndarray):
            theta = self._state["params"]
            aX = np.array([*X, 1])
            result = np.dot(aX, theta[0])
            return result
    return (LinearRegression,)


@app.cell
def _(pd):
    df = pd.read_csv("datasets/Salary_dataset.csv")
    df = df.sample(frac=1)
    X, y = df[["YearsExperience"]], df["Salary"]
    return X, y


@app.cell
def _(LinearRegression, X, y):
    model = LinearRegression(X.to_numpy(), y.to_numpy())
    model.fit()
    return (model,)


@app.cell
def _(X, model, plt, y):
    plt.scatter(X, y)
    plt.plot(X, [model.predict(x) for x in X.to_numpy()], color="red")
    plt.title("Salary Expectations")
    plt.xlabel("Years of Experience")
    plt.ylabel("Salary")
    return


@app.cell
def _(mo):
    user_value = mo.ui.slider(0, 100, show_value=True, label="Years of Experience")
    user_value
    return (user_value,)


@app.cell
def _(mo, model, np, user_value):
    prediction = model.predict(np.array([user_value.value]))

    mo.md(f"Predicted Salary: £{prediction:,.2f}")
    return


if __name__ == "__main__":
    app.run()
