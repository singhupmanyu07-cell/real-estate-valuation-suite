import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic data
n_samples = 3000

# Features
area_sqft = np.random.randint(500, 5000, n_samples)
rooms = np.random.randint(1, 10, n_samples)
location_rating = np.random.randint(1, 11, n_samples)
property_age = np.random.randint(0, 100, n_samples)

data = pd.DataFrame({
    'Area_sqft': area_sqft,
    'Rooms': rooms,
    'Location_Rating': location_rating,
    'Property_Age': property_age
})

# Define target variable (Price)
# Base price + Area contribution + Room contribution + Location contribution - Age depreciation + noise
base_price = 50000
price = (
    base_price 
    + (data['Area_sqft'] * 150) 
    + (data['Rooms'] * 12000) 
    + (data['Location_Rating'] * 25000) 
    - (data['Property_Age'] * 1500)
)

# Add noise (standard deviation of 20000)
noise = np.random.normal(0, 20000, n_samples)
data['Price'] = price + noise

# Ensure no negative prices
data['Price'] = np.clip(data['Price'], a_min=10000, a_max=None)

# Split features and target
X = data.drop('Price', axis=1)
y = data['Price']

print(f"Dataset generated. Shape: {data.shape}")
print(f"Average House Price: ${y.mean():.2f}")

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the Random Forest Regressor model
print("Training Random Forest Regressor...")
model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"\nModel RMSE: ${rmse:.2f}")
print(f"Model R-squared: {r2:.4f}")

# Save the model
model_filename = 'house_model.joblib'
joblib.dump(model, model_filename)
print(f"Model saved successfully to {model_filename}")
