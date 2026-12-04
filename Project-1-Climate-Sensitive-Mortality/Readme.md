# Predicting Climate-Sensitive Mortality in Uganda

**Author:** Precious Atanda
**Programme:** Incubator Hub Data Science Class

An end-to-end machine learning project that predicts whether a recorded death in Uganda was from a **climate-sensitive cause** (`1`) or not (`0`). It uses each person's demographics, the location and date of death, and the weather at the time.

---

## 1. Problem Statement

Each row in the dataset is one death record. The goal is to predict, for each record, whether the death is climate-sensitive. This is a **binary classification** problem.

A model like this could help health planners see which groups and periods carry the highest risk of climate-sensitive deaths, so they can plan resources and early warnings in advance.

---

## 2. Dataset

| File | Rows | Description |
|---|---|---|
| `Train (1).csv` | 3,146 | Death records with the target column `is_climate_sensitive` |
| `Test.csv` | 1,030 | Death records without the target; used for final predictions |
| `data_dictionary.csv` | – | Description of each column |

**Features:** `zone` (Rural / Peri-urban), `gender`, `deathdate`, `age`, `avg_temperature`, `max_temperature`, `min_temperature`, `precipitation`, `latitude`, `longitude`, `location`

**Target:** `is_climate_sensitive`. 65% of training records are climate-sensitive (class 1), so the classes are moderately imbalanced.

> The optional *downloaded climate features* dataset (7/30/90-day rainfall, temperature, NDVI, elevation) was **not** used in this project. It is listed under Recommendations.

---

## 3. Project Structure

```
├── Climate_Sensitive_mortality_prediction.ipynb   # Full analysis and modelling notebook
├── Train (1).csv                                  # Training data
├── Test.csv                                       # Test data
├── cleaned_train_data.csv                         # Train data after cleaning
├── cleaned_test_data.csv                          # Test data after cleaning
├── Health_Predictions.csv                         # Final predictions (ID, is_climate_sensitive)
├── Confusion Matrix.png                           # Confusion matrix of the final model
├── ROC Curve.png                                  # ROC curve of the final model
└── README.md
```

---

## 4. Workflow

### 4.1 Data Inspection
- Checked the shape, data types, missing values and duplicates of both datasets.
- **No missing values** were found.
- With the unique `ID` column excluded, **2 duplicate records** were found in Train and removed (3,144 rows remain). No rows were removed from Test, because every Test ID needs a prediction.

### 4.2 Data Cleaning
- Converted `deathdate` from text to `datetime`.
- Found one location spelled two ways. Grouping by latitude and longitude **confirmed it was the same place**, so the two spellings were merged in both Train and Test.
- **Dropped `location`**: the Test set contains 10 locations that never appear in Train, and `latitude`/`longitude` carry the same geographic information.

### 4.3 Exploratory Data Analysis
- **Age** has the strongest relationship with the target (correlation −0.44). Climate-sensitive deaths have a median age of about **1 year**, so most of them are young children.
- **Zone** and **gender** show only small differences in climate-sensitive rates (under 4 percentage points).
- The climate-sensitive share **falls over the years** (correlation with death year −0.17), while the rate by month stays fairly stable.
- `max_temperature` is highly correlated with `avg_temperature` (0.92), which indicates **multicollinearity**.
- The weather features show very weak *linear* relationships with the target.

### 4.4 Feature Engineering
A single `prepare()` function applies the same steps to Train and Test:
- Extracted `deathmonth` and `deathyear` from `deathdate`, then dropped the raw date.
- Dropped `max_temperature` because of multicollinearity.
- Created age groups and ordinal-encoded them.
- Encoded `zone` (Rural = 0, Peri-urban = 1) and `gender` (Female = 0, Male = 1).

### 4.5 Modelling
- Split Train 80/20 into training and validation sets, **stratified** on the target, with `random_state=42`.
- Models compared:
  1. `DummyClassifier` (most frequent class) as the **baseline**
  2. `LogisticRegression` inside a `Pipeline` with `StandardScaler`, so the scaler is fitted only on training data and does not leak information
  3. `RandomForestClassifier`
  4. `GradientBoostingClassifier`
- Models were compared with **5-fold stratified, shuffled cross-validation**.
- Gradient Boosting was tuned with `GridSearchCV` over `n_estimators`, `learning_rate` and `max_depth`.

### 4.6 Evaluation Metric
**ROC-AUC** is the primary metric. The baseline reaches 65% accuracy just by predicting the majority class, so accuracy is misleading here. ROC-AUC measures how well a model ranks the two classes across all thresholds, and the baseline scores exactly 0.50 on it. Accuracy and macro F1 are reported as supporting metrics.

---

## 5. Results

### Validation set (20% hold-out)

| Model | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|
| Dummy Classifier (baseline) | 0.650 | 0.394 | 0.500 |
| Logistic Regression | 0.747 | 0.711 | 0.813 |
| Random Forest | 0.731 | 0.697 | 0.808 |
| Gradient Boosting | 0.746 | 0.710 | 0.818 |

### 5-fold cross-validation (ROC-AUC)

| Model | Mean ± Std |
|---|---|
| Dummy Classifier | 0.500 ± 0.000 |
| Logistic Regression | 0.811 ± 0.011 |
| Random Forest | 0.804 ± 0.021 |
| **Gradient Boosting** | **0.817 ± 0.012** |

**Final model:** Gradient Boosting, tuned with `learning_rate=0.05`, `max_depth=3` and `n_estimators=100`. It was refit on the full training data to produce `Health_Predictions.csv`.

Tuning gave no meaningful improvement over the default settings. This suggests performance is limited by the available features rather than by the hyperparameters. Logistic Regression performs almost as well and would be a reasonable, simpler alternative.

---

## 6. Key Findings

- **Age dominates the predictions** (about 64% of feature importance). Young children make up most climate-sensitive deaths.
- **Death year is the second most important feature** (about 22%), reflecting the falling climate-sensitive share over time.
- **The same-day weather features contribute little**, which suggests short-term weather alone does not explain climate-sensitive mortality.
- The model catches most climate-sensitive deaths (high recall for class 1) but misclassifies more of the non-climate-sensitive deaths.

---

## 7. Limitations

- **Geographic extrapolation:** 177 Test records have coordinates outside the geographic range of the training data.
- **Year effect:** the falling trend over time may come from changes in how deaths were recorded or classified rather than from climate. Tree-based models also cannot extrapolate to years beyond the training data.
- **Limited climate information:** only same-day weather was used. Longer-term conditions such as accumulated rainfall were not captured.
- **Default threshold:** predictions use the default 0.5 probability threshold, which may not match the real-world costs of false positives and false negatives.

---

## 8. Recommendations

- Add the **lagged climate features** (7/30/90-day rainfall and temperature, NDVI, elevation) from the downloaded climate dataset.
- Test the year effect with a **time-based validation** (train on earlier years, validate on later ones).
- **Tune the decision threshold** to match the needs of health planners, for example fewer false alarms or fewer missed cases.

---

## 9. How to Run

1. Install the requirements:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
2. Place `Train (1).csv` and `Test.csv` in the same folder as the notebook.
3. Open the notebook in Jupyter Lab and choose **Kernel → Restart & Run All**.
4. The predictions are saved as `Health_Predictions.csv`, with columns `ID` and `is_climate_sensitive` (1,030 rows).

---

## 10. Tools Used

Python · pandas · NumPy · Matplotlib · seaborn · scikit-learn · Jupyter Lab
