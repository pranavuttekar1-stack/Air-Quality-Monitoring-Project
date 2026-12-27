import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

# App title
st.title(" Air Quality Forecast System (Manual Input)")
st.write("Enter today's pollution data and get future AQI & pollutant predictions.")

# Load models and tools
reg_model = joblib.load('Best Regression Model.pkl')
clf_model = joblib.load('classification_model.pkl')
scaler = joblib.load('scaler.pkl')
label_encoder = joblib.load('label_encoder.pkl')
columns = joblib.load('columns.pkl')
pollutants = joblib.load('pollutants.pkl')

# Ask how many future days to predict
num_days = st.number_input(" Number of days to predict:", min_value=1, max_value=30, value=3)

# Ask user for today's pollutant values
st.subheader(" Enter today's pollutant values")
user_input = []
for pollutant in pollutants:
    val = st.number_input(f"{pollutant}:", key=pollutant, step=0.1, format="%.2f")
    user_input.append(val)

# Predict button
if st.button(" Predict Future Pollution Levels"):
    # Repeat user input 10 times to form a valid sequence
    repeated_input = [user_input] * 10
    input_df = pd.DataFrame(repeated_input, columns=pollutants)

    # Fill full DataFrame with zeros for unused columns
    full_input = pd.DataFrame(0, index=np.arange(10), columns=columns)
    full_input[pollutants] = input_df
    scaled_sequence = scaler.transform(full_input.values)

    prediction_sequence = scaled_sequence
    results = []

    for day in range(1, num_days + 1):
        input_seq = prediction_sequence.flatten().reshape(1, -1)
        pred_pollutants = reg_model.predict(input_seq)[0]
        pred_class = clf_model.predict(input_seq)[0]
        aqi_label = label_encoder.inverse_transform([pred_class])[0]

        # Inverse transform predicted values
        dummy_row = np.zeros(len(columns))
        for i, col in enumerate(pollutants):
            dummy_row[columns.index(col)] = pred_pollutants[i]
        original_values = scaler.inverse_transform([dummy_row])[0]

        # Store results
        results.append({
            'Day': day,
            **{col: original_values[columns.index(col)] for col in pollutants},
            'AQI_Bucket': aqi_label
        })

        # Prepare for next day prediction
        next_row = np.zeros(len(columns))
        for i, col in enumerate(pollutants):
            next_row[columns.index(col)] = pred_pollutants[i]
        prediction_sequence = np.vstack((prediction_sequence[1:], next_row.reshape(1, -1)))

    # Show predictions
    for res in results:
        st.subheader(f" Prediction for Day {res['Day']}:")
        for col in pollutants:
            st.write(f"{col}: {res[col]:.2f}")
        st.write(f" AQI Category: **{res['AQI_Bucket']}**")
        st.divider()

    # Save to CSV
    result_df = pd.DataFrame(results)
    result_folder = 'Result'
    os.makedirs(result_folder, exist_ok=True)
    result_file = os.path.join(result_folder, 'manual_input_predictions.csv')
    import os
    file_exists=os.path.exists(result_file)
    result_df.to_csv(result_file,mode='a',header=not file_exists ,index=False)
    st.success(f"  Predictions saved to `{result_file}`")

    