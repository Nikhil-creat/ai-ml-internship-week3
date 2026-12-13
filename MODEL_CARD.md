# Model Card: Customer Churn Classifier (Week 3)

## Model
- **Version:** 1.0.0 (see `CHANGELOG.md`)
- **Type:** Calibrated Logistic Regression inside a scikit-learn `Pipeline` (StandardScaler + OneHotEncoder + model + sigmoid calibration)
- **File:** `models/churn_model.joblib` (settings in `models/model_metadata.json`)
- **Task:** binary classification, predict whether a telecom customer will churn
- **Selection:** best cross-validated ROC-AUC among Logistic Regression, Random Forest, Gradient Boosting, MLP and a voting ensemble. The top models were statistically tied; the simplest was chosen.

## Intended use
Rank customers by churn risk so that retention offers go to the highest-risk group first. It is a decision-support tool for a human retention team.
**Not intended** for any decision that harms a customer (for example refusing service or changing prices for an individual).

## Data
- 3500 customers, 21 raw columns, Telco-style schema (`customer_churn_cleaned.csv` from Week 2).
- **Synthetic** data, generated with NumPy. Results illustrate the method and will differ on real data.
- Split: 80% train (2800) / 20% test (700), stratified, seed 42. The test set was used once.
- Dropped columns: `customerID` (identifier), `tenure_group` (binned copy of `tenure`).

## Performance (test set, 700 customers)
| Metric | Value |
|---|---|
| ROC-AUC | 0.791 (95% CI 0.757 to 0.828) |
| PR-AUC | 0.586 (random guessing = 0.30) |
| Brier score | 0.167 (0.194 before calibration) |
| At profit threshold 0.28: Recall / Precision / F1 | 0.78 / 0.48 / 0.60 |
| Top 20% highest-risk customers contain | 42% of all churners (lift 2.1x) |

## Subgroup check (profit threshold)
| Group | Customers | ROC-AUC | Recall |
|---|---|---|---|
| Female | 349 | 0.77 | 0.73 |
| Male | 351 | 0.81 | 0.82 |
| Not senior | 585 | 0.80 | 0.78 |
| Senior | 115 | 0.77 | 0.78 |

Performance is similar across groups. Differences in flag rates mostly follow differences in churn rate between these small samples.

## Uncertainty, explanations and monitoring
- **Uncertainty:** split conformal prediction (10% error level) returns Stay, Churn or Uncertain. On the test set it is decisive for 67% of customers with 83% accuracy; the rest should be reviewed by a person.
- **Explanations:** reason codes list the features that raise or lower each customer's risk (rank agreement with the model 0.996).
- **Monitoring:** `monitor.py` compares new batches with the training data using PSI (warn 0.10, alert 0.25) and the KS test.
- **Integrity and input checks:** the model file's SHA-256 is verified at load time, and inputs are validated against `models/schema.json` before scoring.

## Limitations
- Trained on synthetic data; never validated on real customers or in production.
- Misses about 22% of churners at the chosen threshold; missed customers tend to be long-tenure, lower-bill customers who look loyal.
- Business value figures rest on illustrative assumptions (offer cost $75, 30% save rate, customer value $889). Replace them with real figures before use.
- Static model: churn behaviour changes, so it must be monitored and retrained. Drift scenarios in the notebook are simulated.
- Conformal coverage is approximate (0.7 to 2.4 points under target on 700 test customers).

## Ethical considerations
Only account and billing attributes are used. Gender is a feature column in the data but the model is checked for equal performance across gender and age group. A real deployment should review whether each feature is appropriate and legal to use.

## Maintenance
Re-train when the data changes, track ROC-AUC and calibration over time, and re-check the threshold when the offer cost or save rate changes.
