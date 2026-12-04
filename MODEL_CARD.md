# LoanIntel AI — model card

This model predicts *labels in a historical loan-approval dataset* for demonstration and education. It is NOT appropriate for actual creditworthiness screening, consumer lending decisions or adverse-action notices.

## Dataset

External open-source-hosted CSV: https://raw.githubusercontent.com/mukulkatewa/loan-approval-prediction/c6b67d1908984ec2e3ce5d13f3c0cbdcbf3293a7/data/loan_approval_dataset.csv
The hosting repository does not identify a clear license for the dataset. Its provenance, usage rights, representativeness, and acquisition method have **not** been independently validated. This project does not redistribute the raw CSV.

## Training

Run `python machine_learning/train.py`. The script downloads the pinned CSV, uses an 80/20 stratified split (seed 42), and tunes Logistic Regression, Decision Tree, Random Forest and SVC by five-fold stratified CV F1 on training data. It picks a winner without looking at test labels, then evaluates the held-out test set.

All verified scores are generated in `backend/artifacts/evaluation_metrics.json`. Never substitute sample percentages for actual verified scores.

## Feature policy

The prediction deliberately excludes education and identifiers. It uses employment status, dependents, credit score, income, requested loan amount/term, and declared assets. Other variables might still function as proxies for protected characteristics. No fairness or drift audit suitable for real lending has been conducted.

## Interpretation and limitations

Predicted probabilities are classifier estimates, NOT calibrated odds of approval by a lender. The local explanations use feature replacement rather than SHAP and are not causal. The source appears to have stylized values and unknown selection criteria. Do not enter real personal financial information. Browser history is anonymous and only stored in session storage.
