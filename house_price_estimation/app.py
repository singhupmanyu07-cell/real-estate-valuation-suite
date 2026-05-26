from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import shap
import numpy as np

app = Flask(__name__)

# Load the trained model
try:
    model = joblib.load('house_model.joblib')
    # Initialize the SHAP explainer
    explainer = shap.TreeExplainer(model)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    explainer = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not explainer:
        return jsonify({'error': 'Model is not loaded.'}), 500
        
    try:
        data = request.json
        
        # Extract features in the correct order
        features = ['Area_sqft', 'Rooms', 'Location_Rating', 'Property_Age']
        
        # Build the input dataframe
        input_data = pd.DataFrame([{f: float(data.get(f, 0)) for f in features}])
        
        # Make prediction (House Price)
        predicted_price = model.predict(input_data)[0]
        
        # Calculate SHAP values for this specific instance
        shap_values = explainer.shap_values(input_data)
        
        # For a regressor, shap_values is typically a 2D array: (n_samples, n_features)
        # Or an Explanation object depending on SHAP version. We handle the basic array case.
        if isinstance(shap_values, list):
            shap_vals = shap_values[0]
        else:
            if len(shap_values.shape) == 2:
                shap_vals = shap_values[0]
            else:
                shap_vals = shap_values
        
        # The base value (expected value over the background dataset)
        expected_value = explainer.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[0]
            
        # Format feature importances
        feature_importance = [
            {'feature': f, 'value': float(v)} 
            for f, v in zip(features, shap_vals)
        ]
        
        # Sort by absolute impact
        feature_importance.sort(key=lambda x: abs(x['value']), reverse=True)
        
        return jsonify({
            'predicted_price': float(predicted_price),
            'base_value': float(expected_value),
            'feature_importance': feature_importance
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5002)
