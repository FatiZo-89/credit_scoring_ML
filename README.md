# Credit Scoring Model: Predicting Creditworthiness with Machine Learning

A machine learning project that predicts whether a loan applicant is likely to **default** or **repay**, based on personal, loan and credit-history data. Three classification algorithms are trained, compared and evaluated with metrics adapted to imbalanced data.

## Objective

Predict an individual's creditworthiness from past financial data, using classification algorithms and a rigorous evaluation (Precision, Recall, F1-Score, ROC-AUC).

## Dataset

**Credit Risk Dataset** (Kaggle): 32,581 loan applicants and 12 columns.

| Column | Description |
|---|---|
| `person_age` | Age of the applicant |
| `person_income` | Annual income |
| `person_home_ownership` | RENT, OWN, MORTGAGE or OTHER |
| `person_emp_length` | Employment length (years) |
| `loan_intent` | Purpose of the loan (education, medical, venture, personal, debt consolidation, home improvement) |
| `loan_grade` | Loan grade from A (safest) to G (riskiest) |
| `loan_amnt` | Loan amount |
| `loan_int_rate` | Interest rate (%) |
| `loan_percent_income` | Loan amount as a share of annual income |
| `cb_person_default_on_file` | Previous default on file (Y/N) |
| `cb_person_cred_hist_length` | Length of credit history (years) |
| **`loan_status`** | **Target**: 0 = repaid, 1 = default |

The classes are **imbalanced**: about 78% good payers and 22% defaults.

## Methodology

1. **Exploration and cleaning**
   - Missing values in `person_emp_length` and `loan_int_rate` (median imputation inside the pipeline, to avoid data leakage).
   - Removal of impossible outliers (ages above 80, employment length above 60 years).
2. **Feature engineering and encoding**
   - Ordinal encoding of `loan_grade` (A = 1 ... G = 7), since the grades have a natural order.
   - Binary encoding of `cb_person_default_on_file` (N = 0, Y = 1).
   - One-hot encoding of `loan_intent` and `person_home_ownership`.
3. **Train / test split**: 80/20, stratified on the target to keep the 78/22 ratio in both sets. The test set is never rebalanced.
4. **Handling class imbalance**: `class_weight='balanced'` on all three models.
5. **Models compared**
   - Logistic Regression (baseline, with feature scaling)
   - Decision Tree
   - Random Forest
6. **Evaluation**: Precision, Recall, F1-Score and ROC-AUC on the default class, confusion matrices, ROC curves.
7. **Decision threshold analysis**: precision / recall trade-off using out-of-fold predictions on the training set, then a single evaluation on the test set.

## Results

Evaluation on the held-out test set (6,517 applicants, 1,422 defaults), default threshold of 0.50:

| Model | Precision | Recall | F1-Score | Accuracy |
|---|---|---|---|---|
| Logistic Regression | 0.745 | 0.514 | 0.608 | 0.856 |
| Decision Tree | 0.964 | 0.624 | 0.757 | 0.913 |
| **Random Forest** | **0.966** | **0.722** | **0.827** | **0.934** |

**Random Forest** is the best model. It detects about 72% of the defaults while wrongly rejecting only 36 good applicants out of more than 5,000.

### Threshold analysis (Random Forest, cross-validated on the training set)

| Threshold | Precision | Recall | F1-Score |
|---|---|---|---|
| 0.50 | 0.960 | 0.725 | 0.826 |
| 0.45 | 0.947 | 0.736 | 0.828 |
| 0.40 | 0.921 | 0.747 | 0.825 |
| 0.35 | 0.882 | 0.759 | 0.815 |
| 0.30 | 0.835 | 0.776 | 0.804 |
| 0.25 | 0.771 | 0.801 | 0.786 |

Lowering the threshold detects more defaults (higher Recall) at the cost of rejecting more good applicants (lower Precision). The right choice depends on the business cost of a missed default compared with a refused good client.

> ROC-AUC values and curves are available in the notebook.

## Key takeaways

- With imbalanced classes, **accuracy alone is misleading**. Recall, F1 and ROC-AUC on the default class are the metrics that matter.
- `loan_grade` and `loan_int_rate` are set by the lender after a risk assessment. They improve performance but already contain a judgment about risk, so a version of the model without them is more realistic if the prediction must happen before the lender grades the application.
- Preprocessing (imputation, scaling) is done inside a scikit-learn `Pipeline` so that nothing is learned from the test set.

## Repository structure

```
.
├── Credit_Scoring_Model.ipynb   # Full analysis and modelling notebook
├── credit_risk_dataset.csv      # Dataset (or download it from Kaggle)
└── README.md
```

## How to run

```bash
git clone https://github.com/FatiZo-89/Credit_Scoring_ML.git
cd Credit_Scoring_ML
pip install pandas numpy matplotlib scikit-learn joblib jupyter
jupyter notebook Credit_Scoring_Model.ipynb
```

Run the notebook cells from top to bottom. Make sure the dataset file is in the same folder as the notebook, or update the path in the loading cell.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter Notebook / Google Colab.

## Possible improvements

- Compare against a version without `loan_grade` and `loan_int_rate`.
- Test SMOTENC against `class_weight='balanced'`.
- Hyperparameter tuning (`RandomizedSearchCV`) and gradient boosting models (XGBoost, LightGBM).
- Model explainability with SHAP.
- Interactive dashboard (Power BI) and a small web demo.

## Author

**Fatima Zahra ESSAIDI **
Data Science, AI student (Licence Actuarial Science and Artificial Intelligence)
LinkedIn:(https://www.linkedin.com/in/fatima-zahra-essaidi-1750b2339)
Email : fatimazahraessaidi8@gmail.com
