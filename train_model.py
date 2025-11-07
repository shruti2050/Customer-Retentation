import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# ------------------------------
# File Paths
# ------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "Telco Customer Churn")

train_path = os.path.join(DATA_DIR, "train.csv")
val_path = os.path.join(DATA_DIR, "validation.csv")
test_path = os.path.join(DATA_DIR, "test.csv")

# ------------------------------
# Load and Combine Data
# ------------------------------
train_df = pd.read_csv(train_path)
val_df = pd.read_csv(val_path)
test_df = pd.read_csv(test_path)

data = pd.concat([train_df, val_df], ignore_index=True)

# ------------------------------
# Split Features & Target
# ------------------------------
X_train = data.drop('Churn', axis=1)
y_train = data['Churn']

X_test = test_df.drop('Churn', axis=1)
y_test = test_df['Churn']

# ------------------------------
# Encoding Categorical Columns
# ------------------------------
X_train = pd.get_dummies(X_train, drop_first=True)
X_test = pd.get_dummies(X_test, drop_first=True)

# Align columns between train/test
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# ------------------------------
# Feature Scaling
# ------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------
# Train Logistic Regression Model
# ------------------------------
model = LogisticRegression(max_iter=1000, solver='lbfgs')
model.fit(X_train_scaled, y_train)

# ------------------------------
# Evaluate Model
# ------------------------------
y_pred = model.predict(X_test_scaled)
print("\n✅ Model Evaluation:")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# ------------------------------
# Save Model, Scaler, and Columns
# ------------------------------
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(model, os.path.join(MODEL_DIR, "logistic_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(list(X_train.columns), os.path.join(MODEL_DIR, "model_columns.pkl"))

print("\n✅ All model files saved successfully in 'models/' directory.")
