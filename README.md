# Real Estate Valuation & Estimation Suite 🏡⚡

A dual predictive modeling suite containing a real estate pricing forecaster and a household monthly electricity billing estimator.

## 🌟 Key Sub-Projects

### 1. House Price Regressor (`house_price_estimation/`)
*   **Description**: A high-accuracy model predicting property pricing based on physical attributes.
*   **Model**: Random Forest Regressor trained on features (Area in square feet, Standalone Rooms count, Location Rating, and Property Age).
*   **API/Frontend**: Deployed via Flask with a web dashboard demonstrating predictions.
*   **Tech Stack**: `scikit-learn`, `joblib`, `flask`, HTML5/CSS3.

### 2. Electricity Consumption Estimator (`household_electricity_predictor/`)
*   **Description**: A predictive model estimating household monthly electricity consumption and bills.
*   **Model**: Linear Regression model predicting utility billing based on active appliance counts, daily usage hours, and household occupancy scale.
*   **API/Frontend**: Deployed via Flask with a simple interactive slider input page.
*   **Tech Stack**: `scikit-learn`, `pandas`, `numpy`, `flask`.

---

## 🛠️ Tech Stack & Dependencies

*   **Languages**: Python 3.x
*   **Machine Learning / Data Science**: `scikit-learn`, `pandas`, `numpy`, `joblib`, `matplotlib`
*   **Web API & Frontend**: `flask`, HTML5, CSS3

---

## 🚀 Running Locally

### 1. Setup Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate   # On Windows
source venv/bin/activate  # On macOS/Linux
```

### 2. Install Dependencies
```bash
pip install flask pandas numpy scikit-learn joblib matplotlib
```

### 3. Run the Sub-Projects
Each sub-project is self-contained:

*   **House Price Estimation**:
    ```bash
    cd house_price_estimation
    python app.py
    ```
    Open `http://127.0.0.1:5000` in your browser.

*   **Household Electricity Predictor**:
    ```bash
    cd household_electricity_predictor
    python app.py
    ```
    Open `http://127.0.0.1:5000` in your browser.
