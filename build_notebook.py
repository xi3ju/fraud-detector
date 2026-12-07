"""Build fraud_detector.ipynb with nbformat.

Run once the real dataset is in data/creditcard.csv:
    python build_notebook.py
Then execute it:
    .venv/bin/jupyter nbconvert --to notebook --execute fraud_detector.ipynb \
        --output fraud_detector.ipynb --allow-errors
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


# ---------------------------------------------------------------- title
md("""
# 💳 Credit Card Fraud Detector

**The project:** find the fraudulent transactions in 284,807 real European
credit-card transactions from September 2013. Only **492 of them (0.17%)**
are fraud — and that tiny number is the whole point of this project.

**The dataset** (Kaggle, ULB Machine Learning Group): each row is one
transaction. `Time` is seconds since the first transaction, `Amount` is the
money, `V1`–`V28` are anonymised features (PCA-transformed to protect
privacy), and `Class` is the answer: `0` = legit, `1` = fraud.

**The one big lesson:** on data this imbalanced, **accuracy lies**.
A model that predicts "not fraud" for *everything* scores 99.8% — and
catches zero fraud. So we judge models on **precision** and **recall**,
not accuracy.
""")

# ---------------------------------------------------------------- cell 1
md("""
## Cell 1 — Imports + load the data
Run this cell first. Everything below depends on it.
""")
code("""
# Cell 1 — imports + load the data (RUN THIS FIRST)
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

%matplotlib inline
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("deep")
np.random.seed(42)

df = pd.read_csv("data/creditcard.csv")
print("Shape:", df.shape)
print("Columns:", list(df.columns))
df.head()
""")

# ---------------------------------------------------------------- EDA
md("""
## Looking at the data first (EDA)
Before training anything, let's see what we're dealing with: how many
transactions, how many are fraud, and what the money looks like.
""")
code("""
# How imbalanced is it, really?
counts = df["Class"].value_counts()
fraud_rate = counts[1] / len(df) * 100
print(f"Legit transactions: {counts[0]:,}")
print(f"Fraud transactions: {counts[1]:,}")
print(f"Fraud rate: {fraud_rate:.3f}%  — about 1 in every 579 transactions")
print()
print(df.describe()[["Time", "Amount"]].round(2))
""")

code("""
# Class distribution — the red sliver is all the fraud there is
ax = df["Class"].value_counts().plot(kind="bar", color=["#2e7d32", "#c62828"])
ax.set_xticklabels(["Legit (0)", "Fraud (1)"], rotation=0)
ax.set_ylabel("Transactions")
ax.set_title("Class distribution: fraud is a tiny sliver")
for bar in ax.patches:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5000,
            f"{int(bar.get_height()):,}", ha="center")
plt.tight_layout()
plt.show()
""")

code("""
# How much money is involved? Fraud amounts vs legit amounts
for label, group in [("Legit", df[df["Class"] == 0]), ("Fraud", df[df["Class"] == 1])]:
    print(f"{label}: median €{group['Amount'].median():.2f} | "
          f"mean €{group['Amount'].mean():.2f} | max €{group['Amount'].max():.2f}")

plt.figure(figsize=(8, 4))
plt.hist(df[df["Class"] == 0]["Amount"], bins=50, alpha=0.6, label="Legit", color="#2e7d32")
plt.hist(df[df["Class"] == 1]["Amount"], bins=50, alpha=0.8, label="Fraud", color="#c62828")
plt.xscale("log")
plt.xlabel("Transaction amount (€, log scale)")
plt.ylabel("Transactions")
plt.title("Amount distribution: fraud hides among small amounts too")
plt.legend()
plt.tight_layout()
plt.show()
""")

# ---------------------------------------------------------------- accuracy lie
md("""
## ⚠️ The accuracy lie
Here's the most important cell in the whole notebook. A model that
predicts **"not fraud" for every single transaction** — the laziest
possible model — scores about **99.8% accuracy**. Sounds great.
It catches **zero** fraud. Accuracy is useless here, because the
99.8% just reflects that 99.8% of transactions are legit anyway.

That's why we use **precision** (of the transactions we flag as fraud,
how many really are fraud?) and **recall** (of all the real fraud,
how much did we catch?) instead.
""")
code("""
# The dummy: predict "not fraud" for everything
X_all = df.drop(columns=["Class"])
y_all = df["Class"]

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_all, y_all)
dummy_pred = dummy.predict(X_all)

print(f"Dummy accuracy: {accuracy_score(y_all, dummy_pred):.4f}  <-- looks amazing")
print(f"Dummy recall:   {recall_score(y_all, dummy_pred):.4f}  <-- catches NOTHING")
print(f"Dummy precision: {precision_score(y_all, dummy_pred, zero_division=0):.4f}")
print()
print("Confusion matrix (rows = actual, columns = predicted):")
print(confusion_matrix(y_all, dummy_pred))
print()
print(">>> 99.8% accurate, 0 fraud caught. Accuracy lies on imbalanced data.")
""")

# ---------------------------------------------------------------- split
md("""
## Train / test split
We hold out 20% of the data as a test set the models never see during
training — that's how we know the scores are honest. `stratify` keeps
the same 0.17% fraud rate in both halves, and `random_state=42` makes
the split the same every time you run it.

**Scaling:** `V1`–`V28` are already scaled (PCA). Only `Time` and
`Amount` need `StandardScaler` — and the scaler is fitted on the
training data only, so no information leaks from the test set.
""")
code("""
# Stratified split + scale Time and Amount (fit on train only!)
X = df.drop(columns=["Class"])
y = df["Class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Train: {X_train.shape[0]:,} rows, {y_train.sum()} fraud")
print(f"Test:  {X_test.shape[0]:,} rows, {y_test.sum()} fraud")

cols_to_scale = ["Time", "Amount"]
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
print("Scaled Time and Amount. V1-V28 were already scaled.")
""")

# ---------------------------------------------------------------- helper
md("""
## A helper to score every model the same way
One function, used for every model: accuracy, precision, recall, F1,
average precision, and the confusion matrix. Results go into a dict
so we can compare all models in one table at the end.
""")
code("""
# One scoring function for every model
results = {}

def evaluate(name, y_true, y_pred, y_score):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "avg_precision": average_precision_score(y_true, y_score),
    }
    results[name] = metrics
    print(f"--- {name} ---")
    for key, value in metrics.items():
        print(f"  {key:15s} {value:.4f}")
    print("  Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_true, y_pred))
    return metrics
""")

# ---------------------------------------------------------------- LR
md("""
## Model 1 — Logistic Regression
The classic first model: it draws one straight line through the data
and turns it into a fraud probability. Simple, fast, and a good
baseline before anything fancier.
""")
code("""
# Model 1: Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)

lr_pred = lr.predict(X_test_scaled)
lr_score = lr.predict_proba(X_test_scaled)[:, 1]
evaluate("Logistic Regression", y_test, lr_pred, lr_score)
""")

# ---------------------------------------------------------------- RF
md("""
## Model 2 — Random Forest
100 decision trees that vote. It can learn wiggly, non-linear patterns
that a straight line can't — usually much better recall on fraud.
Takes a couple of minutes on CPU; that's normal.
""")
code("""
# Model 2: Random Forest (100 trees)
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train_scaled, y_train)

rf_pred = rf.predict(X_test_scaled)
rf_score = rf.predict_proba(X_test_scaled)[:, 1]
evaluate("Random Forest", y_test, rf_pred, rf_score)
""")

# ---------------------------------------------------------------- SMOTE
md("""
## Fixing the imbalance — SMOTE (training data only!)
The models above only saw 394 fraud examples in training. SMOTE
(Synthetic Minority Over-sampling Technique) invents new, plausible
fraud examples by interpolating between real fraud cases, until fraud
and legit are balanced in the *training* set.

**Important:** SMOTE touches the training data only. The test set
stays exactly as it is — otherwise we'd be testing on fake data.
Then we retrain logistic regression on the balanced data and watch
what happens to recall.
""")
code("""
# SMOTE on the TRAINING data only — never on the test set
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)
print(f"Before SMOTE: {len(y_train):,} train rows, {y_train.sum()} fraud")
print(f"After SMOTE:  {len(y_train_bal):,} train rows, {y_train_bal.sum()} fraud")

lr_smote = LogisticRegression(max_iter=1000, random_state=42)
lr_smote.fit(X_train_bal, y_train_bal)

lr_smote_pred = lr_smote.predict(X_test_scaled)
lr_smote_score = lr_smote.predict_proba(X_test_scaled)[:, 1]
evaluate("Logistic Regression + SMOTE", y_test, lr_smote_pred, lr_smote_score)
""")

# ---------------------------------------------------------------- comparison
md("""
## Comparing all the models
Same test set, same metrics, one table — plus a precision-recall curve
for each model. On imbalanced data the PR curve matters more than the
ROC curve: it shows the trade-off between catching fraud (recall) and
not crying wolf (precision). The dummy model isn't on the chart — it
never predicts fraud, so it has no curve at all.
""")
code("""
# Comparison table
comparison = pd.DataFrame(results).T.sort_values("f1", ascending=False)
print(comparison.round(4).to_string())
print()
print("Winner by F1:", comparison.index[0])
""")

code("""
# Precision-recall curves, all models on one chart
plt.figure(figsize=(8, 5))
curves = [
    ("Logistic Regression", lr_score),
    ("Random Forest", rf_score),
    ("Logistic Regression + SMOTE", lr_smote_score),
]
for name, score in curves:
    precision, recall, _ = precision_recall_curve(y_test, score)
    ap = average_precision_score(y_test, score)
    plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")

plt.xlabel("Recall  (fraction of fraud caught)")
plt.ylabel("Precision  (fraction of flags that are real fraud)")
plt.title("Precision-Recall curves — higher and further right is better")
plt.legend()
plt.tight_layout()
plt.show()
""")

# ---------------------------------------------------------------- save best
md("""
## Saving the best model
The best model by F1 gets saved with `joblib`, together with the
scaler — so you can load it later and predict on a single new
transaction without retraining.
""")
code("""
# Save the best model (by F1) + the scaler
import os

best_name = comparison.index[0]
best_model = {
    "Logistic Regression": lr,
    "Random Forest": rf,
    "Logistic Regression + SMOTE": lr_smote,
}[best_name]

os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/fraud_model.joblib")
joblib.dump(scaler, "models/scaler.joblib")
print(f"Saved best model ({best_name}) to models/fraud_model.joblib")


def predict_one(raw_row):
    # Predict on ONE raw transaction (a DataFrame row, unscaled).
    # Returns (predicted class, fraud probability).
    model = joblib.load("models/fraud_model.joblib")
    sc = joblib.load("models/scaler.joblib")
    row = raw_row.to_frame().T.copy()
    row[cols_to_scale] = sc.transform(row[cols_to_scale])
    proba = model.predict_proba(row)[0, 1]
    return int(model.predict(row)[0]), float(proba)


# Demo: take a REAL fraud transaction from the test set and ask the model
fraud_row = X_test[y_test == 1].iloc[0]
pred_class, pred_proba = predict_one(fraud_row)
print()
print("Real fraud transaction from the test set:")
print(f"  Actual: FRAUD (1)")
print(f"  Predicted: {'FRAUD (1)' if pred_class == 1 else 'legit (0)'}")
print(f"  Fraud probability: {pred_proba:.4f}")
print(f"  Amount: €{fraud_row['Amount']:.2f}")
""")

# ---------------------------------------------------------------- closing
md("""
## What I learned
- **Accuracy lies on imbalanced data.** A model that predicts "not
  fraud" for everything scores 99.8% and catches nothing. Always look
  at precision and recall.
- **Precision vs recall is a trade-off.** Catching more fraud (high
  recall) means flagging more legit transactions too (lower precision).
  In fraud detection, missing a fraud usually costs more than a false
  alarm — so recall matters most.
- **SMOTE fixes the training imbalance** by inventing plausible fraud
  examples, which pushes recall up — but only ever apply it to the
  training data, never the test set.
- **A stratified split keeps the 0.17% fraud rate** in train and test,
  and fitting the scaler on train only prevents data leakage.

## 🎤 Interview talking points
1. **"Why not accuracy?"** — "With 0.17% fraud, a model that always
   says 'not fraud' is 99.8% accurate and useless. I evaluate on
   precision, recall, F1 and average precision instead."
2. **"What does SMOTE do?"** — "It balances the training set by
   creating synthetic minority examples between real fraud cases, so
   the model actually sees enough fraud to learn from — applied to
   training data only, so the test stays honest."
3. **"Why does the split matter?"** — "I used a stratified split so
   both train and test keep the 0.17% fraud rate, and I fit the scaler
   on training data only to avoid leaking test information."

## Next steps
- Try different thresholds on the predicted probability (e.g. flag
  fraud at 0.3 instead of 0.5) and watch precision/recall move.
- Try `class_weight="balanced"` on logistic regression instead of SMOTE.
- Try XGBoost / LightGBM for a stronger model on the same data.
""")

nb.cells = cells
nbf.write(nb, "fraud_detector.ipynb")
print(f"Wrote fraud_detector.ipynb with {len(cells)} cells")
