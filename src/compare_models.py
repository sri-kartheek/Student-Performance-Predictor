import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import r2_score

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/StudentsPerformance.csv")

# -----------------------------
# Encode categorical columns
# -----------------------------
encoder = LabelEncoder()

for col in df.select_dtypes(include=["object"]).columns:
    df[col] = encoder.fit_transform(df[col])

# -----------------------------
# Features & Target
# -----------------------------
X = df.drop("math score", axis=1)
y = df["math score"]

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Models
# -----------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

print("\n===== MODEL COMPARISON =====\n")

best_score = 0
best_model = ""

for name, model in models.items():

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    score = r2_score(y_test, prediction)

    print(f"{name:<25} R2 Score : {score:.4f}")

    if score > best_score:
        best_score = score
        best_model = name

print("\n=============================")
print("Best Model :", best_model)
print("Best R2 Score :", round(best_score,4))