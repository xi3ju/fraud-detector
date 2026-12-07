# 💳 Credit Card Fraud Detector

Find the fraudulent transactions in **284,807 real European credit-card
transactions** (September 2013, Kaggle ULB dataset). Only **492 of them
(0.17%)** are fraud — and that tiny number is the whole point of this
project.

## The one big lesson

On data this imbalanced, **accuracy lies**. A model that predicts
"not fraud" for *every single transaction* scores **99.8% accuracy** —
and catches **zero** fraud. So this project judges models on
**precision** (of the transactions flagged as fraud, how many really are
fraud?) and **recall** (of all the real fraud, how much did we catch?),
not accuracy.

## Results (real dataset, real run)

Test set: 56,962 transactions (20% stratified hold-out, 98 fraud).
Full notebook run takes ~5 minutes on CPU, no GPU needed.

| Model | Accuracy | Precision | Recall | F1 | Avg Precision |
|---|---:|---:|---:|---:|---:|
| Dummy (predict "not fraud" always) | 0.9983 | 0.0000 | 0.0000 | 0.0000 | 0.0017 |
| Logistic Regression | 0.9992 | 0.8289 | 0.6429 | 0.7241 | 0.7432 |
| **Random Forest (100 trees) — best by F1** | **0.9996** | **0.9412** | **0.8163** | **0.8743** | **0.8734** |
| Logistic Regression + SMOTE | 0.9742 | 0.0580 | 0.9184 | 0.1092 | 0.7249 |

What the table says:
- The dummy proves the lesson: 99.8% accurate, 0 fraud caught.
- Random Forest wins overall: it catches 80 of the 98 test frauds and
  only raises 5 false alarms.
- SMOTE does exactly what the recipe promises — recall jumps
  0.64 → **0.92** (90 of 98 frauds caught) — but at a price: precision
  collapses to 0.058, i.e. 1,461 false alarms. Catching more fraud means
  crying wolf more often. That trade-off is the real lesson of the
  imbalance fix.

## What's inside

- `fraud_detector.ipynb` — the notebook, already executed with outputs
  and charts. Cells are small, each with a plain-English explanation
  above it. Cell 1 is the "run this first" cell (imports + load data).
- `data/creditcard.csv` — the real dataset (144 MB, not for Git — see
  `.gitignore`).
- `download_data.py` — re-downloads + verifies the dataset (checks the
  284,807 rows / 492 fraud and the published SHA-256).
- `models/fraud_model.joblib` + `models/scaler.joblib` — the best model
  (Random Forest) and the scaler, saved by the notebook, with a
  `predict_one()` demo on a real fraud transaction from the test set.
- `requirements.txt`, `build_notebook.py` (regenerates the notebook).

## Requirements

- Python and pip (to create a virtual environment and install `requirements.txt`).
- Jupyter, to run `fraud_detector.ipynb`.
- No GPU needed — the full notebook run takes ~5 minutes on CPU.
- About 144 MB of free disk for the dataset (`data/creditcard.csv`).

## How to run it

```bash
# 1. Make a virtual environment and install the packages
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip

# 2. Get the dataset (already here, but if you start fresh)
python download_data.py
# ...or by hand in ~1 minute: free Kaggle account, download
# https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# and put creditcard.csv in data/

# 3. Open the notebook and run it cell by cell (Cell 1 first)
.venv/bin/jupyter notebook fraud_detector.ipynb  # Windows: .venv\Scripts\jupyter

# ...or run the whole thing headless
.venv/bin/jupyter nbconvert --to notebook --execute fraud_detector.ipynb \
    --output fraud_detector.ipynb --allow-errors
```

**Dataset check:** `download_data.py` (step 2) also verifies the dataset — it checks the 284,807 rows / 492 fraud and the published SHA-256.

## How it works (the pipeline)

1. **EDA** — class counts, fraud rate, class-distribution chart,
   fraud vs legit amount distributions.
2. **The accuracy lie** — dummy classifier, 99.8% accuracy, 0 recall.
3. **Split** — stratified 80/20, `random_state=42` everywhere.
   `StandardScaler` on `Time` and `Amount` only (V1–V28 are already
   PCA-scaled), fitted on train only.
4. **Logistic Regression** → **Random Forest (100 trees)** → **SMOTE
   on training data only + Logistic Regression again**.
5. **Comparison** — one table + one precision-recall curve chart.
6. **Save** the best model (by F1) with joblib + a `predict_one()`
   function for a single transaction.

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

- Move the decision threshold (flag fraud at 0.3 instead of 0.5) and
  watch precision/recall move.
- Try `class_weight="balanced"` on logistic regression instead of SMOTE.
- Try XGBoost / LightGBM for a stronger model on the same data.


## How to verify the saved model

- Run the notebook end to end first: it writes three files to `models/` — `logistic_regression.joblib`, `random_forest.joblib` and `scaler.joblib`. If any of them is missing, the notebook did not finish.
- Use the notebook's `predict_one(row, model)` helper, which returns `0` for a legitimate transaction and `1` for fraud. It expects a full transaction row with all 30 features, and it scales only Time and Amount, in the same column order the model was trained on.
- As a smoke test, the notebook predicts the first fraud row and the first legitimate row: the fraud row should return `1` and the legitimate row should return `0`.
- Do not judge the model on one row: a single correct or incorrect prediction says little. Check the precision, recall and F1 scores reported for the test set (see "How good is it?") before trusting the saved model.


## Troubleshooting a failed dataset download

- `python download_data.py` tries the mirror first (no account needed), then the Kaggle CLI if `~/.kaggle/kaggle.json` exists (a free Kaggle account is needed for that path). If both fail, it prints instructions for downloading the CSV by hand.
- If the script reports that the download failed, run it again first: a failed download is usually a temporary network or mirror problem.
- If the mirror keeps failing, set up the Kaggle path: create a free Kaggle account, generate an API token and save it as `~/.kaggle/kaggle.json`, then run the script again.
- As a last resort, download `creditcard.csv` by hand from the Kaggle dataset page (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `data/creditcard.csv` and run the script again. It will verify the file instead of downloading it.
- If the script says the file failed verification (wrong SHA-256 hash, file size or row count), do not use that file: delete `data/creditcard.csv` and run the script again so it downloads a fresh copy. The notebook refuses to load a file that does not pass all three checks.


## Why only Time and Amount are scaled

- The notebook scales only two columns, Time and Amount, with a StandardScaler. The other features, V1-V28, are already standardized PCA-transformed features from the original dataset, so they are not scaled again.
- Time and Amount are the only raw columns in the dataset. Scaling just those two puts all features on a comparable scale for the models.
- The scaler is fitted on the training set only, then applied to the test set and to new rows in `predict_one`. Fitting it on the whole dataset would leak information from the test set into training.
- The fitted scaler is saved as `models/scaler.joblib`, so predictions on new transactions use exactly the same scaling as training.


## How the train/test split works

- The data is split 80/20 into a training set and a test set, using `train_test_split` with `test_size=0.2`, `stratify=y` and `random_state=42`.
- Stratified means the split keeps the same fraud rate in both sets: with only 492 fraud cases out of 284,807 transactions, a random split could otherwise leave too few fraud cases in the test set to measure anything.
- `random_state=42` makes the split reproducible: re-running the notebook produces the same training and test sets, so results can be compared across runs.
- SMOTE is applied only to the training set, never to the test set. Oversampling the test set would create synthetic fraud cases in the data the model is judged on, and the scores would be fake.
- The test set is held out and used only for evaluation: the reported precision, recall, F1 and ROC-AUC come from the model predicting on transactions it was not trained on.


## How to read the precision-recall curve

- The notebook plots a precision-recall (PR) curve for each model in `images/pr_curve.png`. It shows the trade-off between precision and recall as the model's decision threshold changes.
- Precision is the share of transactions flagged as fraud that really are fraud; recall is the share of real fraud cases the model catches. The results table above reports both for each model.
- A curve that stays near the top-right is better: it keeps both precision and recall high. A curve that drops quickly means the model can only catch more fraud by flagging many legitimate transactions too.
- For this dataset the PR curve matters more than the ROC curve, because fraud is only 492 of 284,807 transactions (0.17%). With such a rare positive class, a model can look good on ROC/AUC while still being poor at actually catching fraud.
- Use the curve together with the reported numbers, not instead of them: the PR curve shows the trade-off, while the precision, recall and F1 scores in "Results (real dataset, real run)" show the result at the threshold the notebook actually uses.
