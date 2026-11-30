<<<<<<< HEAD
# Clinic No-Show Prediction

A decision tree classification model that predicts patient no shows to determine which appointment slots a medical clinic should overbook and to evaluate the financial impact compared to its current scheduling policy.


## Business Problem

The clinic currently holds every appointment slot, resulting in financial losses when patients fail to show up. This project evaluates whether a decision tree can identify appointments that should be overbooked to reduce these losses.

## Dataset

- Source: Course-provided clinic_appointments.csv
- Total appointments: 400
- Features: 7
- No-shows: 91 (22.75%)
- Training set: 280 appointments (70%)
- Test set: 120 appointments (30%)
- Missing values: 0
- Duplicate rows: 0

## Model Specification

- Model: Decision Tree Classifier (V1)
- Target: No-show (1), Checked-in (0)
- Criterion: Gini impurity
- Maximum depth: 3
- Minimum samples per leaf: 10
- Number of leaves: 5
- Random state: 42
- Sampling method: Stratified train-test split

All seven features were provided to the model. The trained tree selected prior no-shows, SMS reminder status, and age.

## Model Performance

Results based on 120 unseen test appointments.

| Metric | Baseline | V1 |
|---|---:|---:|
| True Negatives | 93 | 86 |
| False Positives | 0 | 7 |
| False Negatives | 27 | 7 |
| True Positives | 0 | 20 |
| Accuracy | 77.50% | 88.33% |
| Precision | 0.00%* | 74.07% |
| Recall | 0.00% | 74.07% |

*Baseline precision is undefined because it never predicts a no-show. It is reported as zero.

V1 training accuracy: 83.93%.
V1 testing accuracy: 88.33%.

The training-test comparison shows no obvious evidence of overfitting on this split.

## Business Decision

Overbook an appointment if V1 predicts a no-show. Otherwise, hold the appointment.

| Appointment | Leaf | Estimated No-Show Probability | Decision |
|---|---:|---:|---|
| D | 4 | 55.77% | Overbook |
| E | 7 | 3.55% | Hold |

## Financial Impact

| Metric | Baseline | V1 |
|---|---:|---:|
| Total Test Value | -$3,240 | -$1,260 |
| Value per Appointment | -$27.00 | -$10.50 |
| Annual Projected Value | -$270,000 | -$105,000 |

- Total test savings: $1,980
- Savings per appointment: $16.50
- Reduction in financial losses: 61.11%
- Projected annual savings: $165,000

Annual projection assumes 40 appointments per day, 5 days per week, and 50 operating weeks per year, totaling 10,000 appointments.

## Limitations

The financial projections assume similar future patient characteristics, model performance, appointment costs, and the ability to fill overbooked slots. The dataset is relatively small, and further validation would be necessary before implementing the policy in a real clinic.

## Reproducing the Analysis

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Place clinic_appointments.csv in the project directory.

Run the complete analysis:

```bash
python3 analysis.py
```

The script reproduces the data split, model training, evaluation metrics, appointment decisions, financial calculations, and visualizations.

## Visualizations

### Decision Tree

![Decision Tree](outputs/decision_tree.png)

### Confusion Matrix

![Confusion Matrix](outputs/confusion_matrix.png)

### Financial Comparison

![Financial Comparison](outputs/financial_comparison.png)
=======

>>>>>>> 96e8e5adb4df34c1952085fbf611bdd366ab693c
