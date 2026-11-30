print("Clinic Prediction project is working!")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Load and validate the dataset

df = pd.read_csv("clinic_appointments.csv")

print("\n--- DATASET OVERVIEW ---")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n--- FIRST FIVE ROWS ---")
print(df.head())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

print("\n--- OUTCOME DISTRIBUTION ---")
print(df["no_show"].value_counts())

print("\n--- OUTCOME PERCENTAGES ---")
print(df["no_show"].value_counts(normalize=True).mul(100).round(2))

print("\n--- SUMMARY STATISTICS ---")
print(df.describe().round(2))

# STEP 2: Stratified 70/30 train-test split

from sklearn.model_selection import train_test_split

# Define the independent variables (features)
features = [
    "lead_time_days",
    "prior_no_shows",
    "age",
    "distance_miles",
    "sms_reminder",
    "new_patient",
    "appointment_hour"
]

X = df[features]

# Define the dependent variable (target)
# 0 = checked-in, 1 = no-show
y = df["no_show"].map({
    "checked-in": 0,
    "no-show": 1
})

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\n--- TRAIN-TEST SPLIT ---")
print("Training appointments:", len(X_train))
print("Testing appointments:", len(X_test))

print("\n--- TRAINING CLASS DISTRIBUTION ---")
print(y_train.value_counts().sort_index())
print("Training no-show rate:", round(y_train.mean() * 100, 2), "%")

print("\n--- TESTING CLASS DISTRIBUTION ---")
print(y_test.value_counts().sort_index())
print("Testing no-show rate:", round(y_test.mean() * 100, 2), "%")

# STEP 3: Build decision tree v1

from sklearn.tree import DecisionTreeClassifier, export_text

# Define model
v1 = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_leaf=10,
    random_state=42
)

# Train model using training data only
v1.fit(X_train, y_train)

print("\n--- V1 MODEL SPECIFICATION ---")
print("Model: Decision Tree Classifier")
print("Maximum allowed depth:", v1.max_depth)
print("Actual tree depth:", v1.get_depth())
print("Number of leaves:", v1.get_n_leaves())
print("Minimum samples per leaf:", v1.min_samples_leaf)

# Identify the root feature
root_feature = features[v1.tree_.feature[0]]
root_threshold = v1.tree_.threshold[0]

print("\n--- ROOT SPLIT ---")
print("Root feature:", root_feature)
print("Root threshold:", round(root_threshold, 2))

# Display decision rules
print("\n--- DECISION TREE RULES ---")
print(export_text(v1, feature_names=features))

# Feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": v1.feature_importances_
}).sort_values("Importance", ascending=False)

print("\n--- FEATURE IMPORTANCE ---")
print(importance.to_string(index=False))


# STEP 4: Evaluate baseline vs. v1

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score
)

# Baseline: predict checked-in for every appointment
baseline_predictions = np.zeros(len(y_test), dtype=int)

# V1 predictions
v1_train_predictions = v1.predict(X_train)
v1_test_predictions = v1.predict(X_test)

# Function to evaluate model performance
def evaluate_model(name, actual, predicted):
    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    return {
        "Model": name,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Accuracy (%)": accuracy_score(
            actual, predicted
        ) * 100,
        "Precision (%)": precision_score(
            actual, predicted, zero_division=0
        ) * 100,
        "Recall (%)": recall_score(
            actual, predicted, zero_division=0
        ) * 100
    }

# Evaluate both models on the same test appointments
baseline_results = evaluate_model(
    "Baseline", y_test, baseline_predictions
)

v1_results = evaluate_model(
    "V1", y_test, v1_test_predictions
)

comparison = pd.DataFrame([
    baseline_results,
    v1_results
])

print("\n--- BASELINE VS V1: TEST PERFORMANCE ---")
print(comparison.round(2).to_string(index=False))

# Compare training and testing accuracy
train_accuracy = accuracy_score(
    y_train, v1_train_predictions
) * 100

test_accuracy = accuracy_score(
    y_test, v1_test_predictions
) * 100

print("\n--- OVERFITTING CHECK ---")
print(f"V1 training accuracy: {train_accuracy:.2f}%")
print(f"V1 testing accuracy: {test_accuracy:.2f}%")
print(f"Accuracy gap: {train_accuracy - test_accuracy:.2f} percentage points")


# STEP 5: Visualize the decision tree

from sklearn.tree import plot_tree
from pathlib import Path

# Create a folder for project outputs
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

# Create the decision tree visualization
fig, ax = plt.subplots(figsize=(16, 9))

plot_tree(
    v1,
    feature_names=features,
    class_names=["Show - Hold", "No-show - Overbook"],
    filled=True,
    rounded=True,
    impurity=True,
    proportion=False,
    fontsize=11,
    ax=ax
)

ax.set_title(
    "V1: Clinic No-Show Decision Tree",
    fontsize=18,
    fontweight="bold",
    pad=20
)

plt.tight_layout()


# Save the visualization
plt.savefig(
    output_dir / "decision_tree.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("\n--- DECISION TREE VISUALIZATION ---")
print("Saved to: outputs/decision_tree.png")


# STEP 6: Make decisions for upcoming appointments

# Function that returns the clinic's scheduling decision
def scheduling_decision(appointment):
    appointment_df = pd.DataFrame(
        [appointment], columns=features
    )

    prediction = v1.predict(appointment_df)[0]

    return "Overbook" if prediction == 1 else "Hold"


# Upcoming appointment D
appointment_d = {
    "lead_time_days": 21,
    "prior_no_shows": 1,
    "age": 27,
    "distance_miles": 9.5,
    "sms_reminder": 0,
    "new_patient": 1,
    "appointment_hour": 15
}

# Upcoming appointment E
appointment_e = {
    "lead_time_days": 3,
    "prior_no_shows": 0,
    "age": 61,
    "distance_miles": 2.0,
    "sms_reminder": 1,
    "new_patient": 0,
    "appointment_hour": 9
}


# Evaluate both upcoming appointments
appointments = {
    "D": appointment_d,
    "E": appointment_e
}

print("\n--- UPCOMING APPOINTMENT DECISIONS ---")

for name, appointment in appointments.items():

    appointment_df = pd.DataFrame(
        [appointment], columns=features
    )

    prediction = v1.predict(appointment_df)[0]
    probability = v1.predict_proba(appointment_df)[0][1]
    leaf_id = v1.apply(appointment_df)[0]

    print(f"\nAppointment {name}")
    print("Leaf ID:", leaf_id)
    print("Training samples in leaf:",
          v1.tree_.n_node_samples[leaf_id])
    print(f"Estimated no-show probability: {probability:.2%}")
    print("Prediction:",
          "No-show" if prediction == 1 else "Checked-in")
    print("Decision:", scheduling_decision(appointment))

# STEP 7: Financial value quantification

# Financial assumptions from the assignment
cost_tn = 0
cost_fp = -60
cost_fn = -120
cost_tp = 0

# Function to calculate financial value
def calculate_value(actual, predicted):
    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    total_value = (
        tn * cost_tn
        + fp * cost_fp
        + fn * cost_fn
        + tp * cost_tp
    )

    value_per_appointment = total_value / len(actual)

    return total_value, value_per_appointment


# Baseline financial performance
baseline_total, baseline_per_appointment = calculate_value(
    y_test, baseline_predictions
)

# V1 financial performance
v1_total, v1_per_appointment = calculate_value(
    y_test, v1_test_predictions
)

# Incremental financial improvement
total_savings = v1_total - baseline_total

savings_per_appointment = (
    v1_per_appointment - baseline_per_appointment
)

loss_reduction = (
    total_savings / abs(baseline_total)
) * 100

# Compare financial results
financial_comparison = pd.DataFrame({
    "Model": ["Baseline", "V1"],
    "Total Value ($)": [baseline_total, v1_total],
    "Value per Appointment ($)": [
        baseline_per_appointment,
        v1_per_appointment
    ]
})

print("\n--- FINANCIAL PERFORMANCE ---")
print(financial_comparison.round(2).to_string(index=False))

print("\n--- INCREMENTAL BUSINESS VALUE ---")
print(f"Total test savings: ${total_savings:,.2f}")
print(f"Savings per appointment: ${savings_per_appointment:,.2f}")
print(f"Reduction in financial losses: {loss_reduction:.2f}%")

# Annual business impact
# Assumption: 40 appointments per day,
# 5 days per week, 50 weeks per year

appointments_per_day = 40
days_per_week = 5
weeks_per_year = 50

annual_volume = (
    appointments_per_day
    * days_per_week
    * weeks_per_year
)

annual_baseline = baseline_per_appointment * annual_volume
annual_v1 = v1_per_appointment * annual_volume
annual_savings = savings_per_appointment * annual_volume

print("\n--- ANNUAL BUSINESS IMPACT ---")
print(f"Assumed annual appointments: {annual_volume:,}")
print(f"Baseline annual value: ${annual_baseline:,.2f}")
print(f"V1 annual value: ${annual_v1:,.2f}")
print(f"Projected annual savings: ${annual_savings:,.2f}")


# STEP 8: Generate evaluation and financial charts

from sklearn.metrics import ConfusionMatrixDisplay

# CHART 1: Confusion matrix comparison

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

models = [
    ("Baseline", baseline_predictions),
    ("V1 Decision Tree", v1_test_predictions)
]

for ax, (name, predictions) in zip(axes, models):

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Show", "No-show"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(name, fontsize=14, fontweight="bold")

fig.suptitle(
    "Model Performance on 120 Test Appointments",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    output_dir / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# CHART 2: Financial value comparison

fig, ax = plt.subplots(figsize=(8, 5))

labels = ["Baseline", "V1 Decision Tree"]

losses = [
    abs(baseline_per_appointment),
    abs(v1_per_appointment)
]

bars = ax.bar(
    labels,
    losses,
    color=["#A6A6A6", "#2878B5"],
    width=0.5
)

for bar, loss in zip(bars, losses):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"${loss:.2f}",
        ha="center",
        fontsize=14,
        fontweight="bold"
    )

ax.set_title(
    "Financial Loss per Appointment",
    fontsize=16,
    fontweight="bold"
)

ax.set_ylabel("Loss per appointment ($)")
ax.set_ylim(0, max(losses) * 1.25)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.text(
    0.5,
    0.93,
    f"{loss_reduction:.1f}% reduction in losses",
    transform=ax.transAxes,
    ha="center",
    fontsize=12,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    output_dir / "financial_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("\n--- ADDITIONAL VISUALIZATIONS ---")
print("Saved to: outputs/confusion_matrix.png")
print("Saved to: outputs/financial_comparison.png")