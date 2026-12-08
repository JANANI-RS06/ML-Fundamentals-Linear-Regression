import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from linear_regression import LinearRegressionScratch


# 1. Load dataset
df = pd.read_csv("dataset/winequality-red.csv", sep=";")

X = df.drop("quality", axis=1).values
y = df["quality"].values


# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 3. Standardize features
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)

std[std == 0] = 1

X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std


# 4. Create and train our scratch model
model = LinearRegressionScratch(
    learning_rate=0.05,
    iterations=10000
)

model.fit(X_train_scaled, y_train)


# 5. Make predictions
predictions = model.predict(X_test_scaled)


# 6. Calculate MSE manually
mse = np.mean((y_test - predictions) ** 2)


# 7. Calculate R2 score manually
ss_res = np.sum((y_test - predictions) ** 2)
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)

r2 = 1 - (ss_res / ss_tot)


# 8. Display results
print("\n===== Scratch Linear Regression Results =====")
print("Test MSE:", round(mse, 4))
print("Test R2 Score:", round(r2, 4))


# 9. Plot cost convergence
plt.figure(figsize=(8, 5))
plt.plot(model.cost_history)

plt.xlabel("Iterations")
plt.ylabel("Mean Squared Error")
plt.title("Gradient Descent Cost Convergence")
plt.grid(True)

plt.savefig(
    "outputs/cost_convergence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
# 10. Compare with Scikit-learn Linear Regression

sk_model = LinearRegression()

sk_model.fit(X_train_scaled, y_train)

sk_predictions = sk_model.predict(X_test_scaled)


# Calculate Scikit-learn MSE manually
sk_mse = np.mean((y_test - sk_predictions) ** 2)


# Calculate Scikit-learn R2 manually
sk_ss_res = np.sum((y_test - sk_predictions) ** 2)
sk_ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)

sk_r2 = 1 - (sk_ss_res / sk_ss_tot)


print("\n===== Scikit-learn Linear Regression Results =====")
print("Test MSE:", round(sk_mse, 4))
print("Test R2 Score:", round(sk_r2, 4))


print("\n===== Model Comparison =====")
print("Scratch MSE:", round(mse, 4))
print("Sklearn MSE:", round(sk_mse, 4))

print("Scratch R2:", round(r2, 4))
print("Sklearn R2:", round(sk_r2, 4))

# 11. Simple Linear Regression using Alcohol feature

simple_model = LinearRegressionScratch(
    learning_rate=0.05,
    iterations=10000
)

# Alcohol is the 11th feature (index 10)
X_train_simple = X_train_scaled[:, [10]]
X_test_simple = X_test_scaled[:, [10]]

simple_model.fit(X_train_simple, y_train)

simple_predictions = simple_model.predict(X_test_simple)

simple_mse = np.mean((y_test - simple_predictions) ** 2)

simple_ss_res = np.sum((y_test - simple_predictions) ** 2)
simple_ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)

simple_r2 = 1 - (simple_ss_res / simple_ss_tot)

print("\n===== Simple Linear Regression Results =====")
print("Feature used: Alcohol")
print("Test MSE:", round(simple_mse, 4))
print("Test R2 Score:", round(simple_r2, 4))

print("\n===== Coefficient Comparison =====")

print("Scratch Intercept:", model.theta[0])
print("Sklearn Intercept:", sk_model.intercept_)

print("\nScratch Coefficients:")
print(model.theta[1:])

print("\nSklearn Coefficients:")
print(sk_model.coef_)