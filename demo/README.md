# Fraud Detector — Live Demo (local only, not pushed to GitHub yet)

A static demo page that runs the **real logistic-regression model in the browser**.
No server, no fake predictions.

## Files

- `index.html` — midnight-style demo page (matches Pooja's profile theme)
- `model.json` — exported logistic model: 30 coefficients + intercept,
  StandardScaler mean/scale for Time and Amount, test metrics, top-3 V features,
  and two real sample rows (one fraud, one legit) from the test set
- `train_logistic.py` — retrains the logistic model from `../data/creditcard.csv`
  in pure Python stdlib (this VM has no numpy/scikit-learn/pip, and its Python
  is stripped of `json`/`http` — the script has its own mini JSON writer)

## The demo model — honest numbers

Retrained with the notebook's protocol (stratified 80/20, random_state=42,
scaler on Time/Amount only, fit on train only), minibatch SGD, L2=0.001,
class weights legit=1 / fraud=40. Its **actual** test scores (56,962 rows):

| | |
|---|---|
| Accuracy | 0.9990 |
| Precision | **0.64** |
| Recall | **0.90** |
| F1 | **0.75** |
| TP / FP / TN / FN | 89 / 49 / 56,814 / 10 |

These are **not** the notebook's unweighted logistic scores (0.83 / 0.64 / 0.72)
and **not** the Random Forest scores (0.94 / 0.82 / 0.87) — the class weighting
trades a little precision for recall, and the demo footer says so.

Sample rows (from the test set): fraud row → fraud probability **1.0000**,
legit row → **0.0176**. Sliders verified: pushing V14/V4/V12 fraud-ward on the
legit row moves it to 0.9364, so the sliders genuinely drive the model.

Top V features by |coefficient|: V14 (−0.57), V4 (+0.39), V12 (−0.38).

## Run it locally

Serve over HTTP — `fetch('model.json')` does not work from `file://`:

```
cd demo && python3 -m http.server 8000
# open http://127.0.0.1:8000/index.html
```

Tested here with a socket-based static server (this VM's Python lacks
`http.server`): index.html 200, model.json 200, missing file 404.
