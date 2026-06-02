import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
import os

# -----------------------
# LOAD DATA
# -----------------------
df = pd.read_csv("session_dataset.csv")

# -----------------------
# SPLIT FEATURES / LABEL
# -----------------------
X = df.drop("session_label", axis=1)
y = df["session_label"]

# -----------------------
# TRAIN TEST SPLIT
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------
# HANDLE IMBALANCE
# -----------------------
scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)

# -----------------------
# 🔥 SIMPLER MODEL (LESS OVERCONFIDENT)
# -----------------------
base_model = XGBClassifier(
    n_estimators=200,
    max_depth=4,                 # ↓ reduce complexity
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    gamma=1,
    reg_lambda=2,
    min_child_weight=4,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

# -----------------------
# 🔥 CALIBRATION (VERY IMPORTANT)
# -----------------------
model = CalibratedClassifierCV(base_model, method='sigmoid', cv=3)

# -----------------------
# TRAIN
# -----------------------
model.fit(X_train, y_train)

# -----------------------
# PROBABILITY OUTPUT
# -----------------------
y_probs = model.predict_proba(X_test)[:, 1]

# -----------------------
# 🔥 REMOVE HARD THRESHOLD (only evaluate)
# -----------------------
threshold = 0.50
y_pred = (y_probs > threshold).astype(int)

# -----------------------
# EVALUATION
# -----------------------
print("\nSESSION MODEL PERFORMANCE:\n")
print(classification_report(y_test, y_pred))

# -----------------------
# SAVE MODEL
# -----------------------
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/session_model.pkl")
joblib.dump(X.columns.tolist(), "model/session_features.pkl")

print("✅ Session model saved successfully!")
