import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, classification_report

# Load and preprocess the  dataset 
df = pd.read_csv(r'C:\Users\Admin\Downloads\archive\city_day.csv')

# Drop unused columns
drop_cols = ['City', 'Date', 'Xylene', 'NH3', 'NOx', 'O3', 'AQI', 'Benzene', 'Toluene']
df = df.drop(columns=drop_cols, errors='ignore')

# Handle AQI_Bucket (for classification)
aqi_bucket = df['AQI_Bucket'].ffill().bfill()
df = df.drop(columns=['AQI_Bucket'])

# Keep only numeric data and handle missing values
df = df.select_dtypes(include='number').ffill().bfill()

# Normalize the data
scaler = MinMaxScaler()
scaled_df = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)

# Encode AQI_Bucket
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(aqi_bucket)

# Prepare sequences for supervised learning 
seq_len = 10
pollutants = [col for col in ['PM2.5', 'PM10', 'NO', 'NO2', 'CO', 'SO2'] if col in scaled_df.columns]

X=[]        #Input data from Last 10 days ,Used to predict next day's pollutant and AQI.
y=[]        #Used for regression model.      
y_class=[]  #Used for classification model.

for i in range(seq_len, len(scaled_df)):
    X.append(scaled_df.iloc[i-seq_len:i].values.flatten())      # Sequence input
    y.append(scaled_df.iloc[i][pollutants].values)              # Regression target
    y_class.append(encoded_labels[i])                           # Classification target

X=np.array(X) 
y=np.array(y) 
y_class = np.array(y_class)

# Split data 
X_train, X_test, y_train, y_test, y_train_c, y_test_c = train_test_split(
    X, y, y_class, test_size=0.2, random_state=42
)

# Train Models 

# RandomForest Regressor
print("Training RandomForest Regressor...")
reg_rf = MultiOutputRegressor(RandomForestRegressor(n_estimators=20, random_state=42, n_jobs=-1))
reg_rf.fit(X_train, y_train)

# DecisionTree Regressor
print("Training DecisionTree Regressor...")
reg_dt = MultiOutputRegressor(DecisionTreeRegressor(random_state=42))
reg_dt.fit(X_train, y_train)

# Classifier (AQI Category)
print("Training Classification Model...")
clf_model = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=-1)
clf_model.fit(X_train, y_train_c)

# Evaluation 
# Predict
y_pred_rf = reg_rf.predict(X_test)
y_pred_dt = reg_dt.predict(X_test)
y_pred_c = clf_model.predict(X_test)

# Metrics
mse_rf = mean_squared_error(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

mse_dt = mean_squared_error(y_test, y_pred_dt)
mae_dt = mean_absolute_error(y_test, y_pred_dt)
r2_dt = r2_score(y_test, y_pred_dt)

acc_c = clf_model.score(X_test, y_test_c)

print("\n--- Regression Evaluation ---")
print(f"RandomForest => MSE: {mse_rf:.4f}, MAE: {mae_rf:.4f}, R²: {r2_rf:.4f}")
print(f"DecisionTree => MSE: {mse_dt:.4f}, MAE: {mae_dt:.4f}, R²: {r2_dt:.4f}")

print("\n--- Classification Evaluation ---")
print(f"Accuracy: {acc_c:.4f}")
print("Classification Report:")
print(classification_report(y_test_c, y_pred_c, target_names=label_encoder.classes_))

#Save the Best Regression Model
if (r2_rf >= r2_dt):
    joblib.dump(reg_rf, 'Best Regression Model.pkl')
    print("RandomForest saved as the Best Regression Model.pkl")
else:
    joblib.dump(reg_dt, 'Best Regression Model.pkl')
    print("DecisionTree saved as the Best Regression Model.pkl")

#Save Other Assets 
joblib.dump(clf_model, 'classification_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoder, 'label_encoder.pkl')
joblib.dump(df.columns.tolist(), 'columns.pkl')
joblib.dump(pollutants, 'pollutants.pkl')

print("\n All models and files saved successfully.")
