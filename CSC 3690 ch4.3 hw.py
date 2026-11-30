import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

pd.set_option("display.width", 200, "display.max_columns", None)
df = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")
print(df.head(10))
print("Shape:", df.shape)

df["car_age"] = df["year"].max() - df["year"]
df["brand"] = df["name"].str.split().str[0]

X = pd.get_dummies(
    df[["car_age", "km_driven", "fuel", "seller_type", "transmission", "owner", "brand"]],
    drop_first=True,
)
y = df["selling_price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

model = LinearRegression().fit(X_train, y_train)
y_pred = model.predict(X_test)
print(pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred.round(0)}).head(10))

print("Mean Absolute Error:", round(mean_absolute_error(y_test, y_pred), 2))
print("Mean Squared Error:", round(mean_squared_error(y_test, y_pred) ** 0.5, 2))
print("R squared score  :", round(r2_score(y_test, y_pred), 4))