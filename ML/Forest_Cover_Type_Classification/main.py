import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier, plot_importance
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")


data = pd.read_csv("ML/Forest_Cover_Type_Classification/covertype.csv")

print("Data preview:")
print(data.head())
data.info()  # removed print() to avoid 'None'
print(data['Cover_Type'].value_counts())


# Features & Target
X = data.drop('Cover_Type', axis=1)
y = data['Cover_Type'] - 1  # shift labels for XGBoost (0-indexed)


# Scale continuous features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)


# Model 1: Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

print("\nRandom Forest Results:")
print(classification_report(y_test, rf_preds))

# Confusion Matrix
cm = confusion_matrix(y_test, rf_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=rf.classes_)
disp.plot(cmap="Blues", xticks_rotation=45)
plt.title("Confusion Matrix - Random Forest")
plt.tight_layout()
plt.show()
plt.close()

# Feature importance (RF)
importances = rf.feature_importances_
indices = np.argsort(importances)[-15:]  # Top 15 features
plt.figure(figsize=(8, 6))
plt.barh(range(len(indices)), importances[indices], align='center')
plt.yticks(range(len(indices)), np.array(X.columns)[indices])
plt.title("Top 15 Important Features (Random Forest)")
plt.tight_layout()
plt.show()
plt.close()


# Model 2: XGBoost
xgb = XGBClassifier(
    use_label_encoder=False, 
    eval_metric='mlogloss', 
    random_state=42, 
    n_jobs=-1,
    tree_method="hist",  # Faster training
    n_estimators=50,     # Reduced for speed
    max_depth=10
)
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_test)

print("\nXGBoost Results:")
print(classification_report(y_test, xgb_preds))

# Confusion Matrix
cm = confusion_matrix(y_test, xgb_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=xgb.classes_)
disp.plot(cmap="Greens", xticks_rotation=45)
plt.title("Confusion Matrix - XGBoost")
plt.tight_layout()
plt.show()
plt.close()

# Feature importance (XGB)
plt.figure(figsize=(8, 6))
plot_importance(xgb, max_num_features=15, importance_type="weight")
plt.title("Top 15 Important Features (XGBoost)")
plt.tight_layout()
plt.show()
plt.close()


# Hyperparameter Tuning (Random Forest Example)
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [10, 20],
    'min_samples_split': [2]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid,
    cv=2,       # Fewer folds for speed
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train, y_train)

print("\nBest Parameters (Random Forest):", grid_search.best_params_)
best_rf = grid_search.best_estimator_

best_rf_preds = best_rf.predict(X_test)
print("\nTuned Random Forest Results:")
print(classification_report(y_test, best_rf_preds))
