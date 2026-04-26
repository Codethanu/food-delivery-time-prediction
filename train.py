import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("Food_Delivery_Times.csv")

# Data cleaning
df = df.drop("Order_ID", axis=1)
df.ffill(inplace=True)

# Encoding
le_weather = LabelEncoder()
le_traffic = LabelEncoder()
le_time = LabelEncoder()
le_vehicle = LabelEncoder()

df["Weather"] = le_weather.fit_transform(df["Weather"])
df["Traffic_Level"] = le_traffic.fit_transform(df["Traffic_Level"])
df["Time_of_Day"] = le_time.fit_transform(df["Time_of_Day"])
df["Vehicle_Type"] = le_vehicle.fit_transform(df["Vehicle_Type"])

# Features & target
X = df.drop("Delivery_Time_min", axis=1)
y = df["Delivery_Time_min"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

# Save everything
joblib.dump(model, "model.pkl")
joblib.dump(le_weather, "le_weather.pkl")
joblib.dump(le_traffic, "le_traffic.pkl")
joblib.dump(le_time, "le_time.pkl")
joblib.dump(le_vehicle, "le_vehicle.pkl")

print("Model and encoders saved!")