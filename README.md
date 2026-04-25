# Employee Attrition Prediction

A machine learning project predicting whether an employee will leave the company, built for the SADAIA Applied AI Bootcamp.

**Dataset:** IBM HR Analytics Employee Attrition — `WA_Fn-UseC_-HR-Employee-Attrition.csv`
**Source:** https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
**Task:** Binary Classification
**Winner:** Logistic Regression — higher AUC (0.785) and recall on the at-risk class (0.70)

---

## ML Problem Framing

### 1. Goal

| | |
|---|---|
| **Current solution** | HR reviews exit surveys *after* employees leave — fully reactive |
| **Application** | Early-warning system flagging at-risk employees before resignation |
| **ML Task** | Binary classification: Attrition = Yes / No |

### 2. Clear Use Case for ML

| Factor | Detail |
|---|---|
| **Difference** | ML predicts attrition 3–6 months before it happens; manual review cannot |
| **Cost** | Replacing one employee costs 50–200% of annual salary |
| **Maintenance** | Model retrained quarterly as HR data updates |
| **Expertise** | Requires a data analyst; no specialized ML ops needed at this scale |

### 3. ART Check

| Criterion | Assessment |
|---|---|
| **Available** | 1,470 records, 35 features, zero missing values |
| **Relevant** | All features directly relate to job conditions, satisfaction, and demographics |
| **Trustworthy** | Published by IBM data scientists — fictional but widely validated |

### 4. Data Quantity and Quality

- 1,470 records, 35 features, 0 missing values
- Class imbalance: ~16% attrition (Yes), ~84% stay (No)
- 4 constant/ID columns dropped: `EmployeeCount`, `StandardHours`, `Over18`, `EmployeeNumber`
- Class imbalance handled via `class_weight='balanced'`

### 5. Feature Engineering

| Feature | Formula | Business Meaning |
|---|---|---|
| `SatisfactionScore` | (JobSat + EnvSat + RelSat + WLB) / 4 | Composite employee wellbeing signal |
| `IncomePerYear` | MonthlyIncome / (TotalWorkingYears + 1) | Detects underpayment relative to experience |
| `PromotionLag` | YearsSinceLastPromotion - YearsInCurrentRole | Captures career stagnation |
| `ManagerLoyalty` | YearsWithCurrManager / (YearsAtCompany + 1) | Proxy for relationship stability |

### 6. Feature Predictive Power (ANOVA F-Score, top 6 — fit on train set only)

1. `OverTime` — strongest single predictor
2. `TotalWorkingYears` — seniority inversely linked to attrition
3. `Age` — younger employees leave more
4. `ManagerLoyalty` (engineered)
5. `YearsWithCurrManager`
6. `SatisfactionScore` (engineered)

### 7. Prediction and Decision

| Probability | Risk Level | Action |
|---|---|---|
| >= 0.60 | High | Immediate 1:1, compensation review |
| 0.35–0.59 | Medium | Quarterly HR check-in |
| < 0.35 | Low | No action |

### 8. Model Metrics

| Model | CV ROC-AUC | Test ROC-AUC | Recall (Leave) | Precision (Leave) |
|---|---|---|---|---|
| **Logistic Regression** | **0.797 ± 0.035** | **0.785** | **0.70** | 0.31 |
| Random Forest | 0.774 ± 0.044 | 0.777 | 0.15 | 0.33 |

**Winner: Logistic Regression** — higher AUC and substantially higher recall on the at-risk class (0.70 vs 0.15). For HR early-warning, catching leavers matters more than avoiding false alarms. Feature selection and scaling are both fit on the training set only to prevent data leakage.

### 9. Success and Failure Criteria

| | Criteria |
|---|---|
| **Success** | ROC-AUC >= 0.75 on holdout — achieved (0.785) |
| **Failure** | AUC below majority-class baseline (0.50) |

---

## Project Structure

```
employee-attrition/
├── data/
│   └── employee.csv                   # IBM HR dataset
├── notebooks/
│   └── employee_attrition.ipynb       # Full EDA, engineering, modeling
├── models/
│   ├── lr_model.pkl                   # Trained Logistic Regression (winner)
│   ├── rf_model.pkl                   # Trained Random Forest (baseline)
│   ├── scaler.pkl                     # StandardScaler
│   ├── features.json                  # Selected 15 features
│   └── metrics.json                   # Evaluation metrics
├── api/
│   └── main.py                        # FastAPI inference endpoint
├── slides/
│   └── presentation.html              # 14-slide presentation
├── .gitignore
├── pyproject.toml
├── Dockerfile
└── README.md
```

---

## Usage

### 1. Setup

```bash
git clone <repo-url>
cd employee-attrition
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn matplotlib seaborn joblib fastapi uvicorn ipykernel jupyter
```

### 2. Run the Notebook

```bash
venv/bin/jupyter notebook notebooks/employee_attrition.ipynb
```

### 3. Run the API

```bash
uvicorn api.main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for interactive API docs.

### 4. Docker

```bash
docker build -t employee-attrition .
docker run -p 8000:8000 employee-attrition
```
