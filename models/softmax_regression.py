import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class SoftmaxRegression:
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

        self._state = {}

        self._classes = list(set(y)) # remove duplicates and maintain order
        print(self._classes)
    
    def _phi(self, i: int, x):
        numerator = np.exp(np.dot(self._state[i], x))
        denominator = sum(np.exp(np.dot(self._state[s], x)) for s in self._classes)

        result =  numerator / denominator
        return result


    def fit(self):
        X, y = self.X, self.y
        learning_rate = 0.00001

        n_examples, n_features = self.X.shape

        for c in self._classes:
            theta = np.random.rand(n_features+1)
            self._state[c] = theta

        # augment X to include 1 multiplier for bias term
        ones = np.ones((n_examples, 1))
        X = np.hstack((X, ones))

        self.X = X

        for c in self._classes:
            theta = self._state[c]
            converged = False

            while not converged:
                print(theta)
                gradient = sum((self._phi(c, self.X[j]) - int(y[j] == c)) * X[j] for j in range(len(self.X)))
                new_theta = theta - (learning_rate * gradient)

                if np.all(np.abs(new_theta - theta) <= 10 ** -8):
                    converged = True
                    break

                theta = new_theta
                self._state[c] = theta 

    def predict(self, X: np.ndarray):
        predictions = {}
        for c in self._classes:
            aX = np.array([*X, 1])
            result = self._phi(c, aX)
            predictions[c] = result

        print(predictions)

        return predictions
    
df = pd.read_csv("datasets/coffee-health.csv")
df = df.sample(frac=1)
df["healthIssuesMapped"] = df["Health_Issues"].replace({None: 0, "Mild": 1, "Moderate": 2, "Severe": 3}).fillna(0)
# df = df.dropna()
# values_not_in_list = df[~df['healthIssuesMapped'].isin([0, 1, 2, 3])]

s = df["healthIssuesMapped"].value_counts().min()
df = df.groupby("healthIssuesMapped").sample(n=s)

X, y = df[["Coffee_Intake", "Caffeine_mg", "Sleep_Hours", "BMI"]], df["healthIssuesMapped"]
# X_train, y_train, X_test, y_test = X[:s*4], y[:s*4], X[340:], y[340:]

model = SoftmaxRegression(X.to_numpy(), y.to_numpy())
model.fit()
