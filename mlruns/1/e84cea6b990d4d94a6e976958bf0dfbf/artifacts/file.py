import mlflow
import mlflow.sklearn

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import matplotlib.pyplot as plt
import seaborn as sns


mlflow.set_tracking_uri("http://127.0.0.1:5000")

# --------------------------------

# 1. Load Dataset
# --------------------------------

wine = load_wine()

X = wine.data
y = wine.target


# --------------------------------
# 2. Train Test Split
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


# --------------------------------
# 3. Model Parameters
# --------------------------------

max_depth = 3
n_estimators = 10


# --------------------------------
# 4. MLflow Experiment
# --------------------------------

mlflow.set_experiment("Wine_RandomForest_Experiment")

with mlflow.start_run():
    # Model initialization
    model = RandomForestClassifier(
        max_depth=max_depth, n_estimators=n_estimators, random_state=42
    )

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", accuracy)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # --------------------------------
    # 5. Log Parameters
    # --------------------------------

    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("test_size", 0.20)
    mlflow.log_param("random_state", 42)

    # --------------------------------
    # 6. Log Metrics
    # --------------------------------

    mlflow.log_metric("accuracy", accuracy)

    # --------------------------------
    # 7. Confusion Matrix
    # --------------------------------

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=wine.target_names,
        yticklabels=wine.target_names,
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Wine Classification Confusion Matrix")

    plt.savefig("confusion_matrix.png")
    plt.close()

    # Log artifact
    mlflow.log_artifact("confusion_matrix.png")
    mlflow.log_artifact(__file__)
