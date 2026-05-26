from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the model
MODEL_PATH = 'model.pkl'
model = None

if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print(f"Warning: Model not found at {MODEL_PATH}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded.'}), 500

    try:
        data = request.get_json()
        
        appliances = float(data.get('appliances', 0))
        usage_hours = float(data.get('usage_hours', 0))
        household_size = float(data.get('household_size', 0))
        
        features_array = np.array([[appliances, usage_hours, household_size]])
        
        prediction = model.predict(features_array)
        predicted_bill = round(float(prediction[0]), 2)
        
        return jsonify({
            'success': True,
            'prediction': predicted_bill
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5008)
