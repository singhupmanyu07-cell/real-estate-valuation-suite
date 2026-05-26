import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Set seed for reproducibility
np.random.seed(42)
n_samples = 2000

print("Generating synthetic data for Household Electricity Predictor...")
# Features
# Number of appliances: 1 to 20
appliances = np.random.randint(1, 21, n_samples)
# Daily usage hours: 1 to 24 (average total active hours across appliances)
daily_usage_hours = np.random.uniform(1.0, 24.0, n_samples)
# Household size: 1 to 8
household_size = np.random.randint(1, 9, n_samples)

# Monthly Bill calculation (linear approximation)
# Base connection fee = $15
# Each appliance adds ~ $5 to the baseline
# Each usage hour adds ~ $3
# Each person adds ~ $8
noise = np.random.normal(0, 5, n_samples)
monthly_bill = 15 + (5 * appliances) + (3 * daily_usage_hours) + (8 * household_size) + noise

# Ensure no negative bills (though impossible with above formula)
monthly_bill = np.clip(monthly_bill, 15, None)

# Create DataFrame
df = pd.DataFrame({
    'Appliances': appliances,
    'Daily_Usage_Hours': daily_usage_hours,
    'Household_Size': household_size,
    'Monthly_Bill': monthly_bill
})

X = df[['Appliances', 'Daily_Usage_Hours', 'Household_Size']]
y = df['Monthly_Bill']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Linear Regression model...")
model = LinearRegression()
model.fit(X_train, y_train)

train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"Model trained successfully.")
print(f"Train R^2 Score: {train_score:.4f}")
print(f"Test R^2 Score: {test_score:.4f}")

# Save the model
model_path = 'model.pkl'
joblib.dump(model, model_path)
print(f"Model saved to {model_path}")
