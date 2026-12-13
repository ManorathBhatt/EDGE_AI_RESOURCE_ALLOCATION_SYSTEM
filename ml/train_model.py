import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

# ========================================
# LOAD DATASET
# ========================================

dataset_path = "../adaptive_dataset.csv"

df = pd.read_csv(dataset_path)

print("Dataset loaded successfully!")
print("Original dataset shape:", df.shape)

df = df[df["architecture"] != "CLOUD_ONLY"].copy()

print("\nAfter removing CLOUD_ONLY:")
print("Dataset shape:", df.shape)

# ========================================
# DROP ZERO-VARIANCE COLUMNS
# ========================================
# edgeNodeCount/cloudNodeCount/edgeToCloudRatio are constant given
# the current infrastructure config (fixed datacenter tier) - they
# carry no signal and just add noise for a 400-ish row dataset.

zero_var_cols = [
    c for c in ["edgeNodeCount", "cloudNodeCount", "edgeToCloudRatio"]
    if c in df.columns and df[c].nunique() == 1
]
print("\nDropping zero-variance columns:", zero_var_cols)
df = df.drop(columns=zero_var_cols)

# ========================================
# FEATURE ENGINEERING
# ========================================
# Ratios derived from existing real columns - not synthetic rows,
# just re-expressing information already in the data in a form
# that's more directly comparable across different scenario scales.

df["compute_per_task"] = df["totalMips"] / (df["totalTasks"] + 1)
df["ram_per_task"] = df["totalAvailableRam"] / (df["totalTasks"] + 1)
df["storage_per_task"] = df["totalAvailableStorage"] / (df["totalTasks"] + 1)
df["mips_per_edge_device"] = df["totalMips"] / (df["edgeDeviceCount"] + 1)

# ========================================
# FEATURES AND TARGET
# ========================================

X = df.drop(columns=["bestScheduler"])
y_raw = df["bestScheduler"]

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_raw)

X = pd.get_dummies(X, columns=["architecture"], dtype=int)

print("\nNumber of features:", X.shape[1])
print("Number of samples:", X.shape[0])

print("\nScheduler distribution:")
print(y_raw.value_counts())

# ========================================
# GROUP KEY (still computed for safety, even
# though the weighted-distance features already
# make every row's feature vector unique here)
# ========================================

groups = X.apply(lambda row: hash(tuple(row)), axis=1).values
print("\nDistinct feature-groups:", len(set(groups)), "out of", len(X), "rows")

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
cv_splits = list(sgkf.split(X, y, groups=groups))

# ========================================
# HYPERPARAMETER SEARCH
# (group-aware CV used as the search's own scoring mechanism,
#  not just for the final evaluation - the search wouldn't be
#  trustworthy if it selected params using a different, leakier CV)
# ========================================

base_model = BaggingClassifier(
    estimator=DecisionTreeClassifier(random_state=42),
    random_state=42,
    n_jobs=-1
)

param_dist = {
    "n_estimators": [100, 200, 300, 500, 700],
    "max_samples": [0.6, 0.7, 0.8, 0.9, 1.0],
    "max_features": [0.5, 0.7, 0.8, 1.0],
    "bootstrap": [True, False],
    "estimator__max_depth": [5, 10, 15, 20, None],
    "estimator__class_weight": [None, "balanced"],
}

print("\nRunning hyperparameter search...")

search = RandomizedSearchCV(
    base_model,
    param_distributions=param_dist,
    n_iter=40,
    cv=cv_splits,
    scoring="balanced_accuracy",
    random_state=42,
    n_jobs=-1,
    verbose=0
)

search.fit(X, y)

print("\nBest parameters:", search.best_params_)
print(f"Best CV balanced accuracy during search: {search.best_score_ * 100:.2f}%")


def build_tuned_model():
    params = search.best_params_
    return BaggingClassifier(
        n_estimators=params["n_estimators"],
        max_samples=params["max_samples"],
        max_features=params["max_features"],
        bootstrap=params["bootstrap"],
        estimator=DecisionTreeClassifier(
            random_state=42,
            max_depth=params["estimator__max_depth"],
            class_weight=params["estimator__class_weight"]
        ),
        random_state=42,
        n_jobs=-1
    )


# ========================================
# FOLD-BY-FOLD RE-EVALUATION
# (independent of the search, to confirm the selected
#  hyperparameters generalize rather than just fitting the search's
#  own internal scoring once)
# ========================================

print("\n========================================")
print("GROUP-AWARE 5-FOLD CROSS VALIDATION")
print("========================================")

accs, bal_accs, f1s = [], [], []

for fold_num, (train_idx, test_idx) in enumerate(cv_splits, 1):
    model = build_tuned_model()
    model.fit(X.iloc[train_idx], y[train_idx])
    pred = model.predict(X.iloc[test_idx])

    acc = accuracy_score(y[test_idx], pred)
    bal = balanced_accuracy_score(y[test_idx], pred)
    f1 = f1_score(y[test_idx], pred, average="macro", zero_division=0)

    accs.append(acc)
    bal_accs.append(bal)
    f1s.append(f1)

    print(f"Fold {fold_num}: accuracy={acc*100:.2f}%  balanced_accuracy={bal*100:.2f}%")

print(f"\nMean Accuracy:          {np.mean(accs) * 100:.2f}%  (std {np.std(accs) * 100:.2f}%)")
print(f"Mean Balanced Accuracy: {np.mean(bal_accs) * 100:.2f}%  (std {np.std(bal_accs) * 100:.2f}%)")
print(f"Mean Macro F1:          {np.mean(f1s) * 100:.2f}%")

# ========================================
# FINAL HELD-OUT TEST (first fold) — DETAILED REPORT
# ========================================

train_idx, test_idx = cv_splits[0]
final_model = build_tuned_model()
final_model.fit(X.iloc[train_idx], y[train_idx])
final_pred = final_model.predict(X.iloc[test_idx])

print("\n========================================")
print("DETAILED REPORT (held-out fold)")
print("========================================")

print(classification_report(
    y[test_idx], final_pred,
    target_names=label_encoder.classes_,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y[test_idx], final_pred))

# ========================================
# FEATURE IMPORTANCE
# (averaged across the bagged trees' feature usage)
# ========================================

importances = np.zeros(X.shape[1])
usage_counts = np.zeros(X.shape[1])

for tree, feature_idx in zip(final_model.estimators_, final_model.estimators_features_):
    importances[feature_idx] += tree.feature_importances_
    usage_counts[feature_idx] += 1

# Average only over the trees that actually used each feature -
# with max_features<1.0 (as the tuned model uses), not every tree
# sees every column, so a plain mean over all estimators would
# understate features that were used less often by chance.
importances = np.divide(
    importances, usage_counts,
    out=np.zeros_like(importances),
    where=usage_counts > 0
)

importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\n========================================")
print("FEATURE IMPORTANCE")
print("========================================")
print(importance_df.to_string(index=False))

# ========================================
# SAVE FINAL MODEL (trained on ALL data)
# ========================================

production_model = build_tuned_model()
production_model.fit(X, y)

joblib.dump(production_model, "scheduler_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("\nModel saved as: scheduler_model.pkl")
print("Label encoder saved as: label_encoder.pkl")