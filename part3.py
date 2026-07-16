import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = {
    "Study Hours": [5, 6, 7, 8, 9, 10],
    "Sleep Hours": [7, 6, 8, 5, 7, 9],
    "Assignments": [3, 4, 5, 6, 7, 8],
    "Marks": [65, 70, 80, 85, 95, 100]
}

df = pd.DataFrame(data)

print(df)

X = df[["Study Hours", "Sleep Hours", "Assignments"]]
y = df["Marks"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Actual:")
print(y_test.values)

print("Predicted:")
print(y_pred)

rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("RMSE:", rmse)
print("R2 Score:", r2)

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted")
plt.grid(True)
plt.show()