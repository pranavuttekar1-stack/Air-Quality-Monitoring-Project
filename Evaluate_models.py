import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, classification_report
from sklearn.model_selection import train_test_split

#Load Saved Models and Tools 
reg_model = joblib.load('Best Regression Model.pkl')             # Best Regression Model
clf_model = joblib.load('classification_model.pkl')
scaler = joblib.load('scaler.pkl')
label_encoder = joblib.load('label_encoder.pkl')
columns = joblib.load('columns.pkl')
pollutants = joblib.load('pollutants.pkl')

#Load and Preprocess Dataset 
df = pd.read_csv(r'C:\Users\Admin\Downloads\archive\city_day.csv')
aqi_bucket = df['AQI_Bucket'].ffill().bfill()

df = df.drop(columns=[
    'City', 'Date', 'Xylene', 'NH3', 'NOx', 'O3', 'AQI',
    'Benzene', 'Toluene', 'AQI_Bucket'
], errors='ignore')

df = df.select_dtypes(include='number').ffill().bfill()
df = df[columns]  # Ensure consistent column order
scaled_df = pd.DataFrame(scaler.transform(df), columns=columns)

encoded_labels = label_encoder.transform(aqi_bucket)

# Prepare Input Sequences 
seq_len = 10
X=[]
y=[]
y_class = []

for i in range(seq_len, len(scaled_df)):
    X.append(scaled_df.iloc[i-seq_len:i].values.flatten())
    y.append(scaled_df.iloc[i][pollutants].values)
    y_class.append(encoded_labels[i])

X=np.array(X) 
y=np.array(y)
y_class=np.array(y_class)

# Train-Test Split 
X_train, X_test, y_train, y_test, y_train_c, y_test_c = train_test_split(
    X, y, y_class, test_size=0.2, random_state=42)


#Regression Evaluation 
y_pred_reg = reg_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred_reg)
mae = mean_absolute_error(y_test, y_pred_reg)
r2 = r2_score(y_test, y_pred_reg)

print("\n Regression Model Evaluation:")
print(f"  MSE : {mse:.4f}")
print(f"  MAE : {mae:.4f}")
print(f"  R² Score : {r2:.4f}")

# Classification Evaluation 
y_pred_class = clf_model.predict(X_test)
acc = clf_model.score(X_test, y_test_c)
report = classification_report(y_test_c, y_pred_class, target_names=label_encoder.classes_)

print("\n Classification Model Evaluation:")
print(f"Accuracy : {acc:.4f}")
print(f"Classification Report:")
print(report)



