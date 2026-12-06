import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
import joblib

# Load dataset
df = pd.read_csv("landslide_tabular.csv")

# Input features
X = df[['Temperature (°C)', 'Humidity (%)', 'Precipitation (mm)',
        'Soil Moisture (%)', 'Elevation (m)']]

# Target
y = df['Landslide Risk Prediction']  # Classes: Low / Moderate / High / Very High

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Balance the training data using SMOTE
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)

# Train Random Forest classifier with class balancing
risk_model = RandomForestClassifier(
    n_estimators=200, random_state=42
)
risk_model.fit(X_train_bal, y_train_bal)

# Save model and scaler
joblib.dump(risk_model, "tabular_model.pkl")
joblib.dump(scaler, "scaler.pkl")

# Evaluate
y_pred = risk_model.predict(X_test_scaled)
print("Risk Level Prediction Report:\n", classification_report(y_test, y_pred))