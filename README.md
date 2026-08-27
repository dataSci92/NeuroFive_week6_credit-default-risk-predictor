# 💳 Credit Default Risk Predictor

Predicting whether a credit card client will default on their payment next month, using demographic data and 6 months of billing/repayment history.

**[Live app](#) — replace with your Streamlit Cloud URL** | [Case study writeup](CASE_STUDY.md)

## Problem Statement

Banks lose money in two ways when assessing credit risk: extending credit to someone who will default (losses), and denying credit to someone who would have paid reliably (lost revenue, poor customer experience). A well-calibrated early-warning model lets a bank flag high-risk accounts *before* the missed payment happens — enabling proactive outreach, credit limit adjustments, or collections prioritization.

This project builds a binary classifier that predicts the probability a client defaults on their next payment, using the [UCI "Default of Credit Card Clients"](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) dataset — 30,000 real credit card clients in Taiwan (2005), with demographic info and 6 months of billing/repayment history.

## Approach

1. **Data cleaning** — fixed undocumented category codes in `EDUCATION` and `MARRIAGE` (values 0, 5, 6 collapsed into "other"); verified no missing values.
2. **EDA** — examined class balance (~22% default rate, imbalanced), and found that recent repayment status is a far stronger signal than demographics: default rate jumps from ~13% to 69%+ once a client is 2+ months delinquent.
3. **Feature engineering** — beyond the raw 23 columns, engineered:
   - `months_late_count` — how many of the last 6 months had a late payment
   - `max_delinquency` — worst delinquency status in the window
   - `utilization` — average bill as a fraction of credit limit
   - `payment_ratio` — how much of the billed amount was actually paid back
   - `bill_trend` — whether the balance is growing or shrinking over time
4. **Modeling** — trained and compared three models: Logistic Regression (baseline, with class-balanced weighting), Random Forest, and Gradient Boosting.
5. **Evaluation** — compared on ROC-AUC, precision, recall, and F1 on a held-out 20% test set, since default rate is imbalanced (accuracy alone is misleading).
6. **Deployment** — packaged the winning model into a Streamlit app so anyone can enter a client profile and get a live risk estimate.

## Results

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.745 | 0.44 | 0.60 | 0.51 |
| Random Forest | 0.778 | 0.48 | 0.61 | 0.54 |
| **Gradient Boosting (selected)** | **0.782** | 0.67 | 0.37 | 0.48 |

Gradient Boosting was selected on ROC-AUC, the standard threshold-independent metric for credit risk ranking. Note the precision/recall tradeoff, though: Gradient Boosting is more precise but catches fewer actual defaulters than Random Forest. In a real deployment, the decision threshold (and possibly the model choice) would depend on the bank's relative cost of a missed default vs. a false alarm — this is a decision threshold tuning problem, not just a model selection problem.

The top predictive features were, in order: most recent repayment status (`PAY_1`), how many months late in the last 6 months (`months_late_count`), and worst delinquency (`max_delinquency`) — confirming that recent behavior predicts risk far better than demographics like age or education.

![Feature Importance](feature_importance.png)

## Repo Structure

```
├── app.py                      # Streamlit app
├── credit_default_model.pkl    # trained model + scaler + feature list
├── data/
│   ├── credit_default.csv          # raw data
│   └── credit_default_clean.csv    # cleaned data
├── 01_eda_cleaning.py           # data cleaning + EDA script
├── 02_train_models.py           # feature engineering + model training/comparison
├── eda_overview.png
├── confusion_matrix.png
├── feature_importance.png
├── model_results.json
├── CASE_STUDY.md                # business case writeup
└── requirements.txt
```

## How to Run

```bash
# clone the repo
git clone <your-repo-url>
cd <repo-folder>

# install dependencies
pip install -r requirements.txt

# (optional) re-run the full pipeline from scratch
python 01_eda_cleaning.py
python 02_train_models.py

# launch the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Data Source

Yeh, I. C. (2016). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

## Author

Built as a portfolio capstone project — see [CASE_STUDY.md](CASE_STUDY.md) for the business framing.
