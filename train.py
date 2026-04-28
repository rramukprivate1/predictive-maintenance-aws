import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import xgboost as xgb
import joblib

# Load data
df = pd.read_csv('data/processed_data.csv')

print("Columns:", df.columns)

# Feature Engineering
df['torque_rolling_mean'] = df['torque'].rolling(5).mean()

# Handle missing values
df = df.bfill()

# Features & target
X = df.drop('failure', axis=1)
y = df['failure']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler
joblib.dump(scaler, 'scaler.pkl')

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y
)

# Train model
model = xgb.XGBClassifier(scale_pos_weight=9)
model.fit(X_train, y_train)

# Save model
model.save_model("model.json")

print("✅ Training complete")