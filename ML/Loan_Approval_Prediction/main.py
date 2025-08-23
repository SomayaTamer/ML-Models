import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    roc_auc_score,
    precision_recall_fscore_support
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline



data = pd.read_csv("ML/Loan_Approval_Prediction/loan_approval_dataset.csv")

# Clean column names
data.columns = data.columns.str.strip().str.lower()

TARGET = "loan_status"

print("Shape:", data.shape)
print("Columns:", list(data.columns))
print(data.head(3))


# Separate X, y
if TARGET not in data.columns:
    raise ValueError(f"Target column '{TARGET}' not found. Update TARGET to the correct column name.")

X = data.drop(columns=[TARGET])
y_raw = data[TARGET].copy()

# Map string targets to 0/1 if needed 
if y_raw.dtype == object:
    mapping = {'Y': 1, 'N': 0, 'Yes': 1, 'No': 0, 'Approved': 1, 'Rejected': 0}
    if set(y_raw.unique()).issubset(mapping.keys()):
        y = y_raw.map(mapping).astype(int)
    else:
        # Fallback to LabelEncoder 
        le = LabelEncoder()
        y = le.fit_transform(y_raw)
        print("LabelEncoder classes for target:", list(le.classes_))
else:
    y = y_raw.astype(int)


cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()

print(f"Numeric columns ({len(num_cols)}):", num_cols[:10], "..." if len(num_cols) > 10 else "")
print(f"Categorical columns ({len(cat_cols)}):", cat_cols[:10], "..." if len(cat_cols) > 10 else "")


# Preprocess: impute + encode + scale
numeric_pre = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()) 
])

categorical_pre = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_pre, num_cols),
        ("cat", categorical_pre, cat_cols),
    ],
    remainder="drop"
)


# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# Pipelines with SMOTE 
# Logistic Regression 
logreg_pipeline = ImbPipeline(steps=[
    ("preprocess", preprocess),
    ("smote", SMOTE(random_state=42)),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs"))
])

# Decision Tree (with class_weight + SMOTE)
tree_pipeline = ImbPipeline(steps=[
    ("preprocess", preprocess),
    ("smote", SMOTE(random_state=42)),
    ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=42))
])


# Fit & evaluate 
def evaluate(model, X_train, y_train, X_test, y_test, name="Model"):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # For ROC-AUC, need probabilities 
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
    except Exception:
        y_proba = None
        auc = np.nan

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))
    if not np.isnan(auc):
        print(f"ROC-AUC: {auc:.4f}")

    # Confusion Matrix
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title(f"Confusion Matrix - {name}")
    plt.show()

    # ROC Curve (if probabilities available)
    if y_proba is not None:
        RocCurveDisplay.from_predictions(y_test, y_proba)
        plt.title(f"ROC Curve - {name}")
        plt.show()

    return {"precision": precision, "recall": recall, "f1": f1, "roc_auc": auc}


metrics_logreg = evaluate(logreg_pipeline, X_train, y_train, X_test, y_test, name="Logistic Regression (SMOTE + class_weight)")
metrics_tree = evaluate(tree_pipeline, X_train, y_train, X_test, y_test, name="Decision Tree (SMOTE + class_weight)")


# Hyperparameter tuning 
logreg_param_grid = {
    "clf__C": [0.25, 1.0, 4.0]
}
logreg_grid = GridSearchCV(
    logreg_pipeline,
    param_grid=logreg_param_grid,
    scoring="f1",  # focus on F1 for imbalanced data
    cv=5,
    n_jobs=-1
)
logreg_grid.fit(X_train, y_train)
print("\nBest Logistic Regression params:", logreg_grid.best_params_)
best_logreg = logreg_grid.best_estimator_
_ = evaluate(best_logreg, X_train, y_train, X_test, y_test, name="Logistic Regression (TUNED)")

tree_param_grid = {
    "clf__max_depth": [4, 6, 10, None],
    "clf__min_samples_split": [2, 10, 30],
    "clf__min_samples_leaf": [1, 5, 10]
}
tree_grid = GridSearchCV(
    tree_pipeline,
    param_grid=tree_param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1
)
tree_grid.fit(X_train, y_train)
print("\nBest Decision Tree params:", tree_grid.best_params_)
best_tree = tree_grid.best_estimator_
_ = evaluate(best_tree, X_train, y_train, X_test, y_test, name="Decision Tree (TUNED)")


# Simple side-by-side summary
def shorten(x): 
    return None if (x is None or np.isnan(x)) else round(float(x), 4)

summary = pd.DataFrame([
    {"Model": "LogReg (baseline)", **{k: shorten(v) for k, v in metrics_logreg.items()}},
    {"Model": "DecisionTree (baseline)", **{k: shorten(v) for k, v in metrics_tree.items()}},
])

print("\nSummary (baseline models):")
print(summary)