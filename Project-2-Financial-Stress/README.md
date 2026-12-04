# Predicting Financial Stress from Mobile Money Transactions

**Author:** Precious Atanda
**Programme:** Incubator Hub Data Science Class (Group 94)

A machine learning project that predicts the **probability** that a mobile money customer will experience financial (liquidity) stress in the next 30 days, using six months of their transaction history.

---

## 1. Problem Statement

Mobile money is central to everyday financial life across Africa. When a customer starts to run into financial trouble, early warning signs often appear in their transaction behaviour before any formal default.

Each row in the dataset is a **customer snapshot**. The goal is to predict the probability that the customer experiences liquidity stress in the next 30 days. This can help **financial institutions** identify at-risk customers early and offer support before the situation gets worse.

### Evaluation metrics

| Metric | Weight | Better when |
|---|---|---|
| Log Loss | 60% | Lower |
| ROC-AUC | 40% | Higher |

Because Log Loss is the main metric, the model outputs **probabilities** (`predict_proba`), not 0/1 labels. To compare models with one number, I used:

```
combined score = 0.6 × Log Loss + 0.4 × (1 − ROC-AUC)      # lower is better
```

---

## 2. Dataset

| File | Rows | Description |
|---|---|---|
| `Train (1).csv` | 40,000 | Customer snapshots with the target `liquidity_stress_next_30d` |
| `Test.csv` | 30,000 | Customer snapshots without the target |
| `data_dictionary.csv` | – | Description of every column |

**183 features in three groups:**
- **Customer profile:** age, gender, region, smartphone, segment (HVC / MVC / LVC), earning pattern, ARPU
- **Transaction behaviour:** for each month M1 (most recent) to M6 (oldest), the volume, total value, highest amount and unique counterparties for 7 transaction types: paybill, merchant payments, transfers from bank, money sent, money received, cash deposits and withdrawals
- **Balance:** average daily balance for each of the 6 months

**Target balance:** 85% not stressed / 15% stressed (strongly imbalanced). No missing values and no duplicates.

> The data files are not included in this repository. Place them in the same folder as the notebook to run it.

---

## 3. Project Structure

```
├── Financial_Stress.ipynb                  # Full analysis and modelling notebook
├── Financial_Stress_Predictions.csv        # Final predictions (ID, probability)
├── Financial_Stress_Project_Report.pdf     # Project report
├── README.md
└── requirements.txt
```

---

## 4. Workflow

### 4.1 Exploratory Data Analysis
- **Segment** was the only profile feature that clearly affected stress: HVC 19%, LVC 17.2%, MVC 12.6%. Region, gender, smartphone and earning pattern were all close to the overall 15%.
- Money columns are **heavily right-skewed** (e.g. mean money sent ≈ 100,764 vs median ≈ 2,195), so I used **medians** to compare groups and **Spearman** correlation.
- **Key finding:** the median balance of stressed customers **dropped about 26% between M4 and M3** (4,630 → 3,424) and stayed low, while non-stressed customers stayed stable.
- The strongest raw feature had a correlation of only **−0.09**, so no single raw column was a good predictor.

### 4.2 Feature Engineering
A single `prepare()` function applies the same steps to Train and Test:

| Feature group | What it measures |
|---|---|
| 6-month totals | Overall activity per transaction type |
| Value trends | Recent 3 months ÷ older 3 months |
| Active months | Months with any activity (out of 6) |
| Balance features | Mean, minimum, volatility and trend of the balance |
| Outflow / inflow ratios | Money going out vs money coming in |
| Withdraw / deposit ratio | Cashing out vs paying in (recent months) |

- **Ratios** instead of differences, so customers with very different amounts of money are comparable (`+1` avoids division by zero)
- **3-month averages** instead of single months, for stability
- Gender and smartphone encoded as 0/1; region, segment and earning pattern **one-hot encoded**
- Test columns aligned to Train with `.reindex(columns=X.columns, fill_value=0)`

**Result:** 233 features, and the best correlation improved from **−0.09 to −0.28** (`bal_trend`).

### 4.3 Modelling
All models were evaluated with **5-fold stratified cross-validation**.

| Model | Log Loss ↓ | ROC-AUC ↑ | Combined ↓ |
|---|---|---|---|
| Dummy (prior) – baseline | 0.4227 | 0.500 | 0.4536 |
| Logistic Regression (log transform + scaler in a pipeline) | 0.2698 | 0.885 | 0.2079 |
| Random Forest | 0.2817 | 0.897 | 0.2100 |
| **HistGradientBoosting** | **0.2406** | **0.913** | **0.1792** |

### 4.4 Class Imbalance Experiment

| Logistic Regression | Log Loss | ROC-AUC |
|---|---|---|
| Normal | 0.270 | 0.885 |
| `class_weight='balanced'` | 0.418 | 0.885 |

Balancing the classes left ROC-AUC unchanged but made Log Loss almost as bad as the Dummy model, because the model's probabilities became too high for most customers. **Since Log Loss is the main metric, I kept the real class proportions** and used stratified folds instead.

### 4.5 Tuning, Calibration and Interpretation
- **Tuning:** `RandomizedSearchCV` on HistGradientBoosting (scoring = Log Loss). Final 5-fold result: **Log Loss 0.2397, ROC-AUC 0.914**, which is only a small gain over the untuned model.
- **Calibration:** the calibration curve follows the diagonal, and the mean predicted probability (0.149) matches the actual stress rate (0.150), so no extra calibration was needed.
- **Feature importance** (permutation importance on Log Loss): `bal_trend` was the most important by a wide margin, followed by `out_in_ratio_recent`, `withdraw_value_trend`, `out_in_ratio_change`, `paybill_value_trend` and `merchantpay_value_trend`. All of the top features were engineered.

---

## 5. Final Results

| | Log Loss | ROC-AUC |
|---|---|---|
| Dummy baseline | 0.423 | 0.500 |
| **Final model (tuned HistGradientBoosting)** | **0.2397** | **0.914** |

The final model was refit on all 40,000 training rows. The submission file has 30,000 rows, no duplicate IDs, probabilities between 0 and 1, and a mean prediction of about 0.153.

---

## 6. Key Findings
- A **falling balance** is the strongest warning sign: a typical stressed customer's recent balance dropped to about **67%** of its earlier level.
- Customers who **spend more than they receive** are more likely to be stressed.
- **High-value customers (HVC)** had the highest stress rate (19%).
- **Feature engineering made the biggest difference**, far more than hyperparameter tuning.

## 7. Limitations
- There is no customer ID, so repeated customers could not be checked.
- The high stress rate among high-value customers could not be fully explained.
- Tuning took a long time for a small improvement.

## 8. Recommendations
- Use the predicted probabilities to **rank customers** and contact the highest-risk ones first with support.
- Add more data, such as loan repayments or airtime purchases.
- Try more feature engineering, such as month-by-month balance changes.

---

## 9. How to Run

1. Clone the repository and install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Place `Train (1).csv` and `Test.csv` in the same folder as the notebook.
3. Open `Financial_Stress.ipynb` in Jupyter Lab and choose **Kernel → Restart & Run All**.
   Hyperparameter tuning takes about 5–15 minutes.
4. The predictions are saved as `Financial_Stress_Predictions.csv`.

## 10. Tools Used
Python · pandas · NumPy · Matplotlib · seaborn · scikit-learn · SciPy · Jupyter Lab
