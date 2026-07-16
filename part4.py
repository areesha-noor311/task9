import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = {
    "Area": [1500, 1800, 2400, 3000, 3500, 1200, 2000],
    "Bedrooms": [3, 4, 4, 5, 5, 2, 3],
    "Age": [10, 8, 5, 3, 2, 15, 7],
    "Distance": [5, 3, 2, 1, 1, 7, 4],
    "Price": [300, 400, 550, 700, 800, 200, 450]
}

df = pd.DataFrame(data)

print(df)

X = df[["Area", "Bedrooms", "Age", "Distance"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Actual Prices:")
print(y_test.values)

print("Predicted Prices:")
print(y_pred)

rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("RMSE:", rmse)
print("R2 Score:", r2)

plt.figure(figsize=(6,6))

plt.scatter(y_test, y_pred, color="blue", s=80)

plt.plot(
    [min(y_test), max(y_test)],
    [min(y_test), max(y_test)],
    color="red"
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted House Prices")
plt.grid(True)

plt.show()

new_house = [[2500, 4, 6, 3]]

prediction = model.predict(new_house)

print("Predicted Price for New House:")
print("Area = 2500")
print("Bedrooms = 4")
print("Age = 6")
print("Distance = 3 km")
print("Predicted Price ($1000):", prediction[0])