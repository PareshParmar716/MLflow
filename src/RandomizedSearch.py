import mlflow
import mlflow.sklearn
import mlflow.data

import pandas as pd
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import accuracy_score, classification_report


# 1. MLflow tracking URI
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# 2. Load dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# 3. Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Random Forest
rf = RandomForestClassifier(random_state=42)

# 5. Hyperparameters
params = {
    "n_estimators": [50, 100],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt"],
}

# 6. GridSearchCV
grd = GridSearchCV(
    estimator=rf, param_grid=params, cv=3, scoring="accuracy", n_jobs=-1, verbose=2
)

# 7. MLflow experiment
mlflow.set_experiment("RandomForest_GridSearch")

with mlflow.start_run(run_name="RandomForest_Tuning"):
    try:
        # Training
        grd.fit(X_train, y_train)

        best_model = grd.best_estimator_

        # Prediction
        y_pred = best_model.predict(X_test)

        # Evaluation
        accuracy = accuracy_score(y_test, y_pred)

        print("Best Parameters:", grd.best_params_)
        print("Best CV Score:", grd.best_score_)
        print("Test Accuracy:", accuracy)

        print(classification_report(y_test, y_pred))

        # Log parameters
        mlflow.log_params(grd.best_params_)

        mlflow.log_param("cv", 3)
        mlflow.log_param("test_size", 0.20)
        mlflow.log_param("random_state", 42)

        # Log metrics
        mlflow.log_metric("best_cv_accuracy", grd.best_score_)
        mlflow.log_metric("test_accuracy", accuracy)

        # Dataset tracking
        train_df = X_train.copy()
        train_df["target"] = y_train

        train_dataset = mlflow.data.from_pandas(train_df, name="training_dataset")

        mlflow.log_input(train_dataset, context="training")

        test_df = X_test.copy()
        test_df["target"] = y_test

        test_dataset = mlflow.data.from_pandas(test_df, name="testing_dataset")

        mlflow.log_input(test_dataset, context="testing")

        # Log model (MLflow 3.x)
        mlflow.sklearn.log_model(sk_model=best_model, name="Random_Forest")

        # Log tags
        mlflow.set_tags(
            {
                "author": "Paresh Parmar",
                "project": "Breast Cancer Classification",
                "algorithm": "Random Forest",
                "framework": "Scikit-learn",
            }
        )

        # Log Python file only when running as a .py script
        if "__file__" in globals():
            script_path = Path(__file__).resolve()
            if script_path.is_file():
                mlflow.log_artifact(str(script_path))

        print("MLflow run completed successfully!")

    except Exception as e:
        print("ERROR:", repr(e))
        raise
