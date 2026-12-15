
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "customer_churn_processed.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "churn_prediction_model.pkl"
METRICS_PATH = BASE_DIR / "data" / "model_performance.csv"
IMPORTANCE_PATH = BASE_DIR / "data" / "feature_importance.csv"

MODEL_DIR.mkdir(exist_ok=True)

# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("Loading customer churn dataset...")

df = pd.read_csv(DATA_PATH)

if "Churn" not in df.columns:
    raise ValueError("Dataset must contain a Churn column.")

X = df.drop(columns=["Churn", "customerID"], errors="ignore")
y = df["Churn"].astype(int)

print("Dataset shape:", df.shape)
print("Features:", X.shape[1])
print("Target distribution:")
print(y.value_counts())

# --------------------------------------------------
# 3. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------------------------
# 4. Preprocessing
# --------------------------------------------------

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="if_binary",
                sparse_output=False
            ),
            categorical_features
        )
    ]
)

# --------------------------------------------------
# 5. Define three ML algorithms
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=5,
        random_state=42
    ),

    "Gaussian Naive Bayes": GaussianNB()
}

trained_models = {}
results = []

# --------------------------------------------------
# 6. Train and evaluate models
# --------------------------------------------------

for name, algorithm in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    scores = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_test, probabilities
        )
    }

    results.append(scores)
    trained_models[name] = pipeline

    print("Accuracy:", round(scores["Accuracy"], 4))
    print("Precision:", round(scores["Precision"], 4))
    print("Recall:", round(scores["Recall"], 4))
    print("F1 Score:", round(scores["F1 Score"], 4))
    print("ROC-AUC:", round(scores["ROC-AUC"], 4))

# --------------------------------------------------
# 7. Compare model performance
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["F1 Score", "ROC-AUC"],
    ascending=False
).reset_index(drop=True)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(METRICS_PATH, index=False)

# --------------------------------------------------
# 8. Select and save best model
# --------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

joblib.dump(best_model, MODEL_PATH)

print("\nBest Model:", best_model_name)
print("Saved model:", MODEL_PATH)

# --------------------------------------------------
# 9. Save Decision Tree feature importance
# --------------------------------------------------

tree_model = trained_models["Decision Tree"]

feature_names = tree_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importance_values = tree_model.named_steps[
    "classifier"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(IMPORTANCE_PATH, index=False)

print("\nDecision Tree feature importance saved.")

print("\nAll three models trained successfully!")
