import pandas as pd
import numpy as np
import joblib
import os

# Load the Saved Models and Tools 
reg_model = joblib.load('Best Regression Model.pkl')             # Automatically use best model
clf_model = joblib.load('classification_model.pkl')
scaler = joblib.load('scaler.pkl')
label_encoder = joblib.load('label_encoder.pkl')
columns = joblib.load('columns.pkl')
pollutants = joblib.load('pollutants.pkl')

#Parameters
seq_len = 10
history_file = 'prediction_history.npz'

# Load and preprocess dataset 
df = pd.read_csv(r'C:\Users\Admin\Downloads\archive\city_day.csv')
df = df.drop(columns=[
    'City', 'Date', 'Xylene', 'NH3', 'NOx', 'O3', 'AQI',
    'Benzene', 'Toluene', 'AQI_Bucket'], errors='ignore')

df = df.select_dtypes(include='number').ffill().bfill()
df = df[columns]                                            # Ensure column order
scaled_df = pd.DataFrame(scaler.transform(df), columns=columns)


# Load Previous Prediction History 
if (os.path.exists(history_file)):
    data = np.load(history_file)
    prediction_sequence = data['sequence']
    day_number = int(data['day'])
    print(f" Loaded previous prediction. Predicting for Day {day_number + 1}")
else:
    prediction_sequence = scaled_df.iloc[-seq_len:].values.copy()
    day_number = 0
    print(" No history found. Predicting for Day 1 (Tomorrow)")


# Predict Next Day pollution and  AQI.
input_data = prediction_sequence.flatten().reshape(1, -1)
predicted_pollution = reg_model.predict(input_data)[0]
predicted_class = clf_model.predict(input_data)[0]
aqi_label = label_encoder.inverse_transform([predicted_class])[0]


# Inverse Scaling
# Create dummy row for inverse transform
dummy_row = np.zeros(len(columns))
for i, col in enumerate(pollutants):
    dummy_row[columns.index(col)] = predicted_pollution[i]

original_values = scaler.inverse_transform([dummy_row])[0]


# Display Results 
print(f"\n Predicted Pollutants for Day {day_number + 1}:")
for col in pollutants:
    print(f" {col}: {original_values[columns.index(col)]:.2f}")

print(f"\n Predicted AQI Bucket: {aqi_label}")

#Update Prediction History for Next Run
new_row = np.zeros(len(columns))
for i, col in enumerate(pollutants):
    new_row[columns.index(col)] = predicted_pollution[i]

# Update the sequence by dropping first and appending new
prediction_sequence = np.vstack((prediction_sequence[1:], new_row.reshape(1, -1)))  

# Save history
np.savez(history_file, sequence=prediction_sequence, day=day_number + 1)


import matplotlib.pyplot as plt

# Ensure 'Result' folder exists


# Get actual values (last known)
actual_scaled = scaled_df.iloc[-1].values
actual_values = scaler.inverse_transform([actual_scaled])[0]

# Prepare data for plotting
actual_list = [actual_values[columns.index(col)] for col in pollutants]
predicted_list = [original_values[columns.index(col)] for col in pollutants]

# Create subplot
num_pollutants = len(pollutants)
fig, axs = plt.subplots(nrows=(num_pollutants + 1) // 2, ncols=2, figsize=(12, 4 * ((num_pollutants + 1) // 2)))
axs = axs.flatten()  # Make it iterable

for i, col in enumerate(pollutants):
    axs[i].bar(['Actual', 'Predicted'],
               [actual_list[i], predicted_list[i]],
               color=['blue', 'green'])
    axs[i].set_title(f'{col} - Day {day_number + 1}')
    axs[i].set_ylabel('Concentration')

# Remove any unused subplots
for j in range(i + 1, len(axs)):
    fig.delaxes(axs[j])

plt.tight_layout()
# Optional: Save full subplot figure

plt.show()

