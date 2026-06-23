import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("customer_churn_dataset_1000.csv")

# Convert target column (IMPORTANT: Capital C)
data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

X = data.drop("Churn", axis=1)
y = data["Churn"]

# -----------------------------
# Identify Columns
# -----------------------------
categorical_cols = X.select_dtypes(include=["object"]).columns
numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns

# -----------------------------
# Preprocessing
# -----------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numerical_cols)
    ]
)

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Define Models
# -----------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
}

results = {}

# -----------------------------
# Train & Compare Models
# -----------------------------
for name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    print(f"\nTraining {name}...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    results[name] = {
        "model": pipeline,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc
    }

    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", round(roc_auc, 3))
    print("-" * 50)

# -----------------------------
# Select Best Model
# -----------------------------
best_model_name = max(results, key=lambda x: results[x]["roc_auc"])
best_pipeline = results[best_model_name]["model"]

print("\nBest Model:", best_model_name)
print("Best ROC-AUC:", round(results[best_model_name]["roc_auc"], 3))

# -----------------------------
# Save Model
# -----------------------------
joblib.dump(best_pipeline, "churn_model.pkl")
print("Best model saved as churn_model.pkl")
