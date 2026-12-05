
"""
Customer Churn Prediction - personal machine learning project (public dataset)

Goal: predict whether a telecom customer will leave ("churn") using
the public Telco Customer Churn dataset.

Steps: load -> inspect -> clean -> preprocess -> train -> evaluate -> interpret
Run:   python churn_prediction.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Saves plots directly to files.
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42

# Load and inspect the dataset.
df = pd.read_csv(DATA_PATH)
print("Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nMissing values per column:\n", df.isna().sum())
print("\nChurn counts:\n", df["Churn"].value_counts())
print("\nChurn percentage:\n", (df["Churn"].value_counts(normalize=True) * 100).round(1))

# Clean the data.
# Converts TotalCharges from text to numeric and handles blank values.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Removes customerID because it is only used to identify customers.
df = df.drop(columns=["customerID"])

# Converts churn labels into binary values.
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Split the features and target.
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Keeps the churn distribution consistent in both datasets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print("\nTrain size:", X_train.shape[0], "| Test size:", X_test.shape[0])

# Prepare the numerical and categorical features.
numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

# Handles missing numerical values and scales the features.
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Handles missing categorical values and converts them into numerical features.
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_cols),
    ("cat", categorical_pipe, categorical_cols),
])

# Trains and evaluates the three classification models.

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=RANDOM_STATE
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        random_state=RANDOM_STATE
    ),
}


results = []
fitted = {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)               # Trains using the training data.
    preds = pipe.predict(X_test)             # Generates predictions for unseen customers.
    fitted[name] = pipe
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1": f1_score(y_test, preds),
    })
    # Displays the model's prediction results in a confusion matrix.
    cm = confusion_matrix(y_test, preds)
    ConfusionMatrixDisplay(cm, display_labels=["Stayed", "Left"]).plot(cmap="Blues")
    plt.title(f"Confusion matrix - {name}")
    plt.savefig(f"confusion_matrix_{name.replace(' ', '_').lower()}.png", dpi=120, bbox_inches="tight")
    plt.close()

results_df = pd.DataFrame(results).round(3)
print("\nModel comparison:\n", results_df.to_string(index=False))
results_df.to_csv("model_results.csv", index=False)

# Identify the most important features using Random Forest.
rf_pipe = fitted["Random Forest"]
feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
importances = rf_pipe.named_steps["model"].feature_importances_
top = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(10)
print("\nTop 10 important features:\n", top.round(3))

# Displays the top features in a chart and saves it.
top.sort_values().plot(kind="barh", figsize=(8, 5))
plt.title("Top 10 features - Random Forest")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120)
plt.close()
