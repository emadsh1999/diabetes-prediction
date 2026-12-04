from pathlib import Path
import warnings

warnings.filterwarnings(
    "ignore",
    message="divide by zero encountered in matmul",
)
warnings.filterwarnings(
    "ignore",
    message="overflow encountered in matmul",
)
warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in matmul",
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def find_dataset() -> Path:
    candidates = [
        Path("data/diabetes.csv"),
        Path("venv/data/diabetes.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find data/diabetes.csv or venv/data/diabetes.csv"
    )


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.drop(columns="Outcome").copy()

    # Zeros are not physiologically possible for these measurements.
    for column in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
        features[column] = features[column].replace(0, np.nan)

    features["BMI_Age"] = features["BMI"] * features["Age"]
    features["Glucose_BMI"] = features["Glucose"] * features["BMI"]
    features["Glucose_Age"] = features["Glucose"] * features["Age"]
    return features


df = pd.read_csv(find_dataset())
X = prepare_features(df)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

logistic_pipeline = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                class_weight="balanced",
                C=0.5,
                max_iter=2000,
                random_state=42,
            ),
        ),
    ]
)

logistic_scores = cross_val_score(
    logistic_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy",
    n_jobs=1,
)
logistic_pipeline.fit(X_train, y_train)

random_forest = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                max_features="sqrt",
                class_weight="balanced",
                random_state=42,
                n_jobs=1,
            ),
        ),
    ]
)
random_forest.fit(X_train, y_train)

models = {
    "Improved Logistic Regression": logistic_pipeline,
    "Improved Random Forest": random_forest,
}

print("Logistic C: 0.5")
print(f"Logistic cross-validation accuracy: {logistic_scores.mean():.4f}")

for name, model in models.items():
    prediction = model.predict(X_test)
    probability = model.predict_proba(X_test)[:, 1]
    print(f"\n{name}")
    print(f"  Accuracy:  {accuracy_score(y_test, prediction):.4f}")
    print(f"  Recall:    {recall_score(y_test, prediction):.4f}")
    print(f"  Precision: {precision_score(y_test, prediction):.4f}")
    print(f"  ROC-AUC:   {roc_auc_score(y_test, probability):.4f}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (name, model) in zip(axes[:2], models.items()):
    matrix = confusion_matrix(y_test, model.predict(X_test))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
    )
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

for name, model in models.items():
    probability = model.predict_proba(X_test)[:, 1]
    false_positive, true_positive, _ = roc_curve(y_test, probability)
    auc = roc_auc_score(y_test, probability)
    axes[2].plot(
        false_positive,
        true_positive,
        label=f"{name} (AUC = {auc:.3f})",
    )

axes[2].plot([0, 1], [0, 1], linestyle="--", color="gray")
axes[2].set_title("ROC Curves")
axes[2].set_xlabel("False Positive Rate")
axes[2].set_ylabel("True Positive Rate")
axes[2].legend()

plt.suptitle("Improved Diabetes Prediction: Model Comparison", fontsize=14)
plt.tight_layout()
plt.savefig("improved_diabetes_results.png", dpi=150)
