from flask import Flask, jsonify,request
import pandas as pd  # Correct the import statement
from flask_cors import CORS
import joblib
from sklearn.preprocessing import MinMaxScaler


app = Flask(__name__)

# Load the pre-trained LSTM model
model = joblib.load('lstm_model.joblib')

# Assuming predictions are stored in a CSV file named 'classified_predictions.csv'
predictions_filename = 'C:\\Users\\srushti\\Desktop\\UI-React\\be_project\\classified_predictions.csv'
predicted_data = pd.read_csv(predictions_filename)
input_data = pd.read_csv('main_data.csv')

scaler = MinMaxScaler(feature_range=(0, 1))

# Normalize the data
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(input_data)

# Adjust threshold values for classification
pressure_threshold = (140, 160)
vibration_threshold = (0.4, 0.6)
temperature_threshold = (30, 38)
volume_flow_threshold = (7.2, 7.7)

# Define fault names and action descriptions
fault_definitions = {
    "Pressure Issue": {
        "action_description": "Check and adjust the pressure settings.",
    },
    "Vibration Issue": {
        "action_description": "Inspect and address any issues causing excessive vibration.",
    },
    "Temperature Issue": {
        "action_description": "Investigate and correct the temperature irregularities.",
    },
    "Volume Flow Issue": {
        "action_description": "Examine and optimize the volume flow system.",
    },
    "Optimal": {
        "action_description": "No specific action required. The system is operating optimally.",
    },
}

# Define a function to classify each row based on the specific thresholds
def classify_row(row):
    if row['Pressure'] <= pressure_threshold[0] or row['Pressure'] >= pressure_threshold[1]:
        return "Pressure Issue"
    elif row['Vibration'] <= vibration_threshold[0] or row['Vibration'] >= vibration_threshold[1]:
        return "Vibration Issue"
    elif row['Temperature'] <= temperature_threshold[0] or row['Temperature'] >= temperature_threshold[1]:
        return "Temperature Issue"
    elif row['Volume_Flow'] <= volume_flow_threshold[0] or row['Volume_Flow'] >= volume_flow_threshold[1]:
        return "Volume Flow Issue"
    else:
        return "Optimal"



batch_counter = 1  # Initialize batch_counter
auto_counter = 1

def get_current_value(i):
    current_value = predicted_data.iloc[i]
    return current_value


@app.route('/login', methods=['POST'])
def login_post():
    # print("login req hit successfully")
    # Retrieve username and password from the request body
    login_data = request.json
    username = login_data.get('username')
    password = login_data.get('password')

    # Example basic authentication check (replace with your actual authentication logic)
    if username == 'admin' and password == 'admin':
        # Redirect to the home page after successful login
        # print("Login successful")
        return jsonify({'status': 'success', 'message': 'Login successful'})
    else:
        print("Login failed")
        return jsonify({'status': 'error', 'message': 'Invalid username or password'})

    
@app.route('/manual_mode_data', methods=['POST'])
def manual_mode_data():
    global batch_counter  # Declare batch_counter as global to modify its value
    current_value = get_current_value(batch_counter)
    batch_counter += 1
    flag = current_value['Fault_Type'] != 'Optimal'
    return jsonify({'output': current_value.to_dict(), 'status': flag})

@app.route('/resolved_data', methods=['GET'])
def resolved_data():
    solution = request.args.get('solution')
    print(solution)
    #add code for adding solution in csv
    return jsonify({'status': 'success', 'message': 'Solution received'})

@app.route('/automatic_mode_data', methods=['GET'])
def automatic_mode():
    global auto_counter

    # Assuming 'data_scaled' is a NumPy array with the scaled data
    current_value = data_scaled[auto_counter: auto_counter + 2]
    auto_counter += 1

    # Reshape the input to match the LSTM model's expected input shape
    X_input = current_value.reshape(1, 2, -1)

    # Make predictions using the pre-trained LSTM model
    prediction = model.predict(X_input)

    # Assuming 'inverse_transform' is a function to invert the scaling
    prediction= scaler.inverse_transform(prediction)

    print(prediction)


    # Classify the row based on the specific thresholds
    classification = classify_row({'Pressure': prediction[0, 0], 'Vibration': prediction[0, 1],
                                   'Temperature': prediction[0, 2], 'Volume_Flow': prediction[0, 3]})

    print(f"Prediction: {prediction}, Classification: {classification}")

    # Get the action description based on the classification
    action_description = fault_definitions[classification]['action_description']
    print("\n" + action_description)

    current_value = scaler.inverse_transform(current_value)

    return jsonify({'status': 'success', 'message': prediction.tolist(), 'classification': classification,
                'action_description': action_description, 'current_value': current_value.tolist()})




if __name__ == '__main__':
    CORS(app)  # Enable CORS for all routes
    app.run(debug=True)
