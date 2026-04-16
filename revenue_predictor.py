import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

# Load dataset
data = pd.read_csv("restaurant_data.csv")

# Convert categorical data (Feature Engineering)
le_day = LabelEncoder()
data['Day'] = le_day.fit_transform(data['Day'])

# Features and target
X = data[['Day', 'Temperature', 'Rain', 'Event']]
y = data['Revenue']

# Train model
model = LinearRegression()
model.fit(X, y)

# Take user input
print("Enter details to predict restaurant revenue:")

day = input("Day (Mon/Tue/Wed/...): ")
temperature = float(input("Temperature: "))
rain = int(input("Rain (0 = No, 1 = Yes): "))
event = int(input("Event (0 = No, 1 = Yes): "))

# Convert day input
day_encoded = le_day.transform([day])[0]

# Prediction
input_data = np.array([[day_encoded, temperature, rain, event]])
prediction = model.predict(input_data)

print(f"\nPredicted Revenue: ₹{prediction[0]:.2f}")