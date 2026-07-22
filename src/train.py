import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================
# Load Dataset
# ============================

df = pd.read_csv("data/StudentsPerformance.csv")

print("Dataset Loaded Successfully!\n")

# ============================
# Encode Categorical Columns
# ============================

label_encoder = LabelEncoder()

categorical_columns = df.select_dtypes(include=['object']).columns

for col in categorical_columns:
    df[col] = label_encoder.fit_transform(df[col])

print("Categorical columns encoded successfully!\n")

# ============================
# Features & Target
# ============================

X = df.drop("math score", axis=1)
y = df["math score"]

# ============================
# Train-Test Split
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

# ============================
# Train Model
# ============================

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# ============================
# Prediction
# ============================

y_pred = model.predict(X_test)

# ============================
# Evaluation
# ============================

print("\n========== MODEL PERFORMANCE ==========")

print(f"R2 Score : {r2_score(y_test, y_pred):.4f}")

print(f"MAE      : {mean_absolute_error(y_test, y_pred):.4f}")

print(f"MSE      : {mean_squared_error(y_test, y_pred):.4f}")

# ============================
# Save Model
# ============================

joblib.dump(model, "model/student_model.pkl")

print("\nModel saved successfully!")