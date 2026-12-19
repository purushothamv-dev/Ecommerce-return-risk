
# Ecommerce-return-risk

A reproducible ML workflow that estimates whether an online order will be returned within 30 days using checkout-time information.

**Data notice:** all included records are synthetic. This portfolio demonstration is not validated for production use and must not be used to deny service or change individual customer treatment.

## What it demonstrates
- 5,000 deterministic synthetic order records.
- Checkout-time-only feature set to reduce target leakage.
- Logistic Regression and Random Forest comparison.
- Precision, recall, F1, F2, ROC-AUC, average precision and confusion matrix.
- Reusable inference pipeline, batch CSV prediction, automated tests and Copilot guidance.

## Features
`item_price`, `discount_pct`, `delivery_days_est`, `category_encoded`, `size_mismatch_flag`, `gift_purchase`, `prior_orders`, `prior_returns`, `customer_tenure_months`, `payment_type_encoded`.

Target: `return_within_30d` (1 = returned, 0 = not returned). Post-purchase fields such as actual delivery time, refund status and return reason are deliberately excluded.

## Windows PowerShell
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.train
python -m src.predict --input data/sample_orders.csv --output reports/sample_predictions.csv
pytest -q
```

Training writes model comparison, metrics, holdout predictions, feature importance and a local model under `reports/`.

## Interpretation and responsible use
Returns are a minority class; accuracy alone can mislead. Review precision, recall, F2 and average precision together. Synthetic results do not establish real retail performance. Real deployment requires representative consented data, time-based validation, leakage checks, calibration, privacy/fairness review, drift monitoring and human-approved use.

## GitHub
Create an empty repository named `Ecommerce-return-risk-ml`, then:
```powershell
git init
git add .
git commit -m "Add e-commerce return risk ML project"
git branch -M main
git remote add origin https://github.com/purushothamv-dev/Ecommerce-return-risk-ml.git
git push -u origin main
```
If Git reports an object-format mismatch, initialize local Git using the format configured for the remote.
