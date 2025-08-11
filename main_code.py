import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, mean_squared_error
#import seaborn as sns
from sklearn.cluster import KMeans
import warnings
from manual_mode import run_manual_mode
from automatic_mode import run_automatic_mode
import joblib

# Suppress all warnings
warnings.simplefilter("ignore")

# Assuming your dataset is a Pandas DataFrame
# Example:
data = pd.read_csv("main_data.csv")

# Normalize the data
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(data)

# Define a function to create sequences for LSTM
def create_sequences(data, seq_length):
    sequences = []
    targets = []
    for i in range(len(data) - seq_length):
        seq = data[i:i+seq_length]
        target = data[i+seq_length]
        sequences.append(seq)
        targets.append(target)
    return np.array(sequences), np.array(targets)

# Set sequence length
sequence_length = 2 # Adjust as needed

# Create sequences and targets
X, y = create_sequences(data_scaled, sequence_length)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build the LSTM model with multiple layers
model = tf.keras.Sequential([
    tf.keras.layers.LSTM(50, activation='relu', return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    tf.keras.layers.Dropout(0.2),  # Dropout layer with 20% dropout rate
    tf.keras.layers.LSTM(50, activation='relu', return_sequences=True),
    tf.keras.layers.Dropout(0.2),  # Dropout layer with 20% dropout rate
    tf.keras.layers.LSTM(50, activation='relu'),
    tf.keras.layers.Dropout(0.2),  # Dropout layer with 20% dropout rate
    tf.keras.layers.Dense(X_train.shape[2], kernel_regularizer=tf.keras.regularizers.l2(0.01))  # L2 regularization with regularization strength 0.01
])
# Adjust optimizer, learning rate, and loss function
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')

# Train the model with more epochs and a larger batch size
model.fit(X_train, y_train, epochs=5, batch_size=64, validation_data=(X_test, y_test))

# Evaluate the model on the test set
y_pred = model.predict(X_test)

# Inverse transform the predicted values
y_pred_inverse_transformed = scaler.inverse_transform(y_pred)

# Create a DataFrame with the original sensor values and the predicted values
predictions_df = pd.DataFrame(data=y_pred_inverse_transformed, columns=data.columns)

# Adjust threshold values for classification
pressure_threshold = (140,160)
vibration_threshold = (0.4,0.6)
temperature_threshold =(30,38)
volume_flow_threshold =(7.2,7.7)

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

# Apply the classification function to each row
predictions_df['Fault_Type'] = predictions_df.apply(classify_row, axis=1)

# Add action descriptions to the DataFrame
predictions_df['Action_Description'] = predictions_df['Fault_Type'].map(lambda x: fault_definitions[x]['action_description'])

# Save the classified data to a new CSV file
predictions_df.to_csv('classified_predictions.csv',index=False)










# Define severity threshold ranges for each parameter/column
pressure_severity_ranges = {
    "high": (180, float('inf')),  # Example: High severity if pressure > 200
    "medium": (170, 180),          # Example: Medium severity if 100 <= pressure <= 200
    "low": (160, 170)                # Example: Low severity if pressure < 100
}
vibration_severity_ranges = {
    "high": (0.7, float('inf')),     # Example: High severity if vibration > 1
    "medium": (0.65, 0.7),            # Example: Medium severity if 0.5 <= vibration <= 1
    "low": (0.6, 0.65)                # Example: Low severity if vibration < 0.5
}
temperature_severity_ranges = {
    "high": (55, float('inf')),    # Example: High severity if temperature > 35
    "medium": (50, 55),            # Example: Medium severity if 30 <= temperature <= 35
    "low": (45, 50)                 # Example: Low severity if temperature < 30
}
volume_flow_severity_ranges = {
    "high": (9, float('inf')),     # Example: High severity if volume flow > 5
    "medium": (8.5, 9),              # Example: Medium severity if 3 <= volume flow <= 5
    "low": (8.0, 8.5)                  # Example: Low severity if volume flow < 3
}

# Define a function to classify each row based on the specific thresholds and severity ranges
def classify_row(row):
    if pressure_severity_ranges["high"][0] <= row['Pressure'] < pressure_severity_ranges["high"][1]:
        return "Pressure Issue", "High Severity"
    elif pressure_severity_ranges["medium"][0] <= row['Pressure'] < pressure_severity_ranges["medium"][1]:
        return "Pressure Issue", "Medium Severity"
    elif pressure_severity_ranges["low"][0] <= row['Pressure'] < pressure_severity_ranges["low"][1]:
        return "Pressure Issue", "Low Severity"
    elif vibration_severity_ranges["high"][0] <= row['Vibration'] < vibration_severity_ranges["high"][1]:
        return "Vibration Issue", "High Severity"
    elif vibration_severity_ranges["medium"][0] <= row['Vibration'] < vibration_severity_ranges["medium"][1]:
        return "Vibration Issue", "Medium Severity"
    elif vibration_severity_ranges["low"][0] <= row['Vibration'] < vibration_severity_ranges["low"][1]:
        return "Vibration Issue", "Low Severity"
    elif temperature_severity_ranges["high"][0] <= row['Temperature'] < temperature_severity_ranges["high"][1]:
        return "Temperature Issue", "High Severity"
    elif temperature_severity_ranges["medium"][0] <= row['Temperature'] < temperature_severity_ranges["medium"][1]:
        return "Temperature Issue", "Medium Severity"
    elif temperature_severity_ranges["low"][0] <= row['Temperature'] < temperature_severity_ranges["low"][1]:
        return "Temperature Issue", "Low Severity"
    elif volume_flow_severity_ranges["high"][0] <= row['Volume_Flow'] < volume_flow_severity_ranges["high"][1]:
        return "Volume Flow Issue", "High Severity"
    elif volume_flow_severity_ranges["medium"][0] <= row['Volume_Flow'] < volume_flow_severity_ranges["medium"][1]:
        return "Volume Flow Issue", "Medium Severity"
    elif volume_flow_severity_ranges["low"][0] <= row['Volume_Flow'] < volume_flow_severity_ranges["low"][1]:
        return "Volume Flow Issue", "Low Severity"
    else:
        return "Optimal", None

# Apply the classification function to each row
predictions_df['Fault_Type'], predictions_df['Severity'] = zip(*predictions_df.apply(classify_row, axis=1))

# Add action descriptions to the DataFrame
predictions_df['Action_Description'] = predictions_df['Fault_Type'].map(lambda x: fault_definitions[x]['action_description'])

# Save the classified data to a new CSV file
predictions_df.to_csv('classified_predictions_with_severity.csv',index=False)




# Assuming 'predictions_df' is your DataFrame with severity information
# Select relevant columns for clustering (e.g., Pressure, Vibration, Temperature, Volume_Flow)
selected_columns = ['Pressure', 'Vibration', 'Temperature', 'Volume_Flow', 'Severity']

# Extract selected columns for clustering
cluster_data = predictions_df[selected_columns]

# Handling null values in the 'Severity' column
cluster_data['Severity'].fillna('Unknown', inplace=True)

# Encode the 'Severity' column as numbers (if not already encoded)
cluster_data['Severity'] = pd.Categorical(cluster_data['Severity'])
cluster_data['Severity_Code'] = cluster_data['Severity'].cat.codes

# Manually map severity levels to specific cluster numbers
severity_to_cluster = {
    'Low Severity': 0,
    'Medium Severity': 1,
    'High Severity': 2,
    'Unknown': 3
}

# Map severity codes to cluster numbers
predictions_df['Cluster'] = cluster_data['Severity'].map(severity_to_cluster)



# Save the DataFrame with clusters to a new CSV file
predictions_df.to_csv('classified_predictions_with_clusters.csv', index=False)






mse = mean_squared_error(y_test, y_pred)
mae = np.mean(np.abs(y_test - y_pred))
rmse = np.sqrt(mse)
r2 = 1 - (mse / np.var(y_test))
print("Mean Squared Error (MSE):", mse)
print("Mean Absolute Error (MAE):", mae)
print("Root Mean Squared Error (RMSE):", rmse)
print("R-squared (R2) Score:", r2)





predicted_data = pd.read_csv('classified_predictions.csv')
joblib.dump(model, 'lstm_model.joblib')

batch_counter = 1

def get_current_batch():
    global batch_counter
    current_batch = predicted_data.iloc[(batch_counter - 1) * 10:batch_counter * 10]
    batch_counter += 1
    return current_batch

while batch_counter <= len(predicted_data) / 10:
    current_batch = get_current_batch()

    mode = input("\nEnter 'manual' for manual mode, 'auto' for automatic mode, or 'exit' to exit: ")

    faults_detected = False

    if mode.lower() == 'manual':
        run_manual_mode(current_batch)
    elif mode.lower() == 'auto':
        run_automatic_mode(current_batch)
    elif mode.lower() == 'exit':
        print("Exiting...")
        break
    else:
        print("Invalid mode entered. Please enter 'manual', 'auto', or 'exit'.")

    batch_counter += 1



# Save the resolved faults to a single CSV file
resolved_faults_filename = 'resolved_faults.csv'
resolved_faults_df = predictions_df[predictions_df['Fault_Type'] != 'Optimal']
resolved_faults_df.to_csv(resolved_faults_filename, index=False)
print(f"\nAll resolved faults saved to CSV: {resolved_faults_filename}")