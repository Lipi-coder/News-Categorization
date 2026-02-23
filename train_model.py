"""
train_model.py  (Run this BEFORE app.py)

- Expects:
    ./data/train.csv  (with columns: "Description", "Class Index", optionally an "id")
    ./data/test.csv   (optional; only used if you want to produce test predictions)
- Produces:
    model.pkl, tfidf.pkl, (mlb.pkl if multilabel)
    test_predictions.csv (if test.csv exists)
"""

import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# -------------------------
# Paths - adjust if needed
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_PATH = os.path.join(DATA_DIR, "train_expanded_english.csv")
TEST_PATH = os.path.join(DATA_DIR, "test_expanded_english.csv") 

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
TFIDF_PATH = os.path.join(BASE_DIR, "tfidf.pkl")
MLB_PATH = os.path.join(BASE_DIR, "mlb.pkl")

# -------------------------
# Load data
# -------------------------
print("📂 Using train file:", TRAIN_PATH)
train = pd.read_csv(TRAIN_PATH)
print("✅ Train Data Shape:", train.shape)
print(train.head(3))

has_test = os.path.exists(TEST_PATH)
if has_test:
    test = pd.read_csv(TEST_PATH)
    print("✅ Test Data Shape:", test.shape)
else:
    test = None

# -------------------------
# Basic checks / column names
# -------------------------
# Change these if your columns are named differently
TEXT_COL = "Description"
LABEL_COL = "Class Index"

if TEXT_COL not in train.columns:
    raise ValueError(f"Train file missing expected text column: '{TEXT_COL}'")
if LABEL_COL not in train.columns:
    raise ValueError(f"Train file missing expected label column: '{LABEL_COL}'")

# -------------------------
# Detect multi-label vs single-label
# -------------------------
# If labels are comma separated strings -> multi-label
example_label_val = train[LABEL_COL].dropna().astype(str).iloc[0]
if (train[LABEL_COL].astype(str).str.contains(",")).any():
    multilabel = True
    print("ℹ️ Detected multi-label classification.")
    # convert CSV string "a,b" -> list ["a","b"]
    train[LABEL_COL] = train[LABEL_COL].astype(str).apply(lambda x: [t.strip() for t in x.split(",") if t.strip()])
else:
    multilabel = False
    print("ℹ️ Detected single-label classification.")

# -------------------------
# Train/val split
# -------------------------
X = train[TEXT_COL].astype(str)
y = train[LABEL_COL]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=None)

# -------------------------
# TF-IDF
# -------------------------
tfidf = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1,2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
if has_test:
    X_test_tfidf = tfidf.transform(test[TEXT_COL].astype(str))

# -------------------------
# Model training
# -------------------------
if multilabel:
    # Multi-label: binarize targets and train One-vs-Rest
    mlb = MultiLabelBinarizer()
    y_train_bin = mlb.fit_transform(y_train)
    y_val_bin = mlb.transform(y_val)

    model = OneVsRestClassifier(LogisticRegression(max_iter=2000, solver="liblinear"))
    model.fit(X_train_tfidf, y_train_bin)

    # Validation predictions
    y_val_pred_bin = model.predict(X_val_tfidf)
    # convert to multi-label sets for reporting
    y_val_true = mlb.inverse_transform(y_val_bin)
    y_val_pred = mlb.inverse_transform(y_val_pred_bin)

    # For sklearn metrics we compute micro/macro using binary arrays
    acc = None  # accuracy is less meaningful for multilabel; skip
    f1 = f1_score(y_val_bin, y_val_pred_bin, average="micro")
    print("✅ Validation F1 (micro):", f1)
    print("\n📊 Some predictions (true -> pred):")
    for true, pred in zip(y_val_true[:5], y_val_pred[:5]):
        print(f"  {true}  -> {pred}")

else:
    # Single-label
    model = LogisticRegression(max_iter=2000, solver="liblinear")
    model.fit(X_train_tfidf, y_train)

    y_val_pred = model.predict(X_val_tfidf)
    acc = accuracy_score(y_val, y_val_pred)
    f1 = f1_score(y_val, y_val_pred, average="weighted")
    print(f"✅ Validation Accuracy: {acc:.4f}")
    print(f"✅ Validation F1 (weighted): {f1:.4f}")
    print("\n📊 Classification Report:\n", classification_report(y_val, y_val_pred))

# -------------------------
# Save artifacts
# -------------------------
joblib.dump(model, MODEL_PATH)
joblib.dump(tfidf, TFIDF_PATH)
saved = ["model.pkl", "tfidf.pkl"]
if multilabel:
    joblib.dump(mlb, MLB_PATH)
    saved.append("mlb.pkl")

print(f"✅ Saved artifacts to {BASE_DIR}: {', '.join(saved)}")

# -------------------------
# Optional: create test predictions CSV
# -------------------------
if has_test:
    if multilabel:
        test_pred_bin = model.predict(X_test_tfidf)
        test_pred_labels = mlb.inverse_transform(test_pred_bin)
        out_df = pd.DataFrame({
            "id": test.get("id", range(len(test))),
            "predicted_label": [";".join(lbls) if len(lbls)>0 else "" for lbls in test_pred_labels]
        })
    else:
        test_pred = model.predict(X_test_tfidf)
        out_df = pd.DataFrame({
            "id": test.get("id", range(len(test))),
            "predicted_label": test_pred
        })
    out_path = os.path.join(BASE_DIR, "test_predictions.csv")
    out_df.to_csv(out_path, index=False)
    print("✅ Test predictions saved to:", out_path)

