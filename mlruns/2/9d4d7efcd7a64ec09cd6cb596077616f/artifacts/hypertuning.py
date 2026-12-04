from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("http://127.0.0.1:5000")
# Load dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Random Forest model
rf = RandomForestClassifier(random_state=42)

# Small hyperparameter grid
params = {
    "n_estimators": [50, 100],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt"],
}

# Grid Search
grd = GridSearchCV(
    estimator=rf, param_grid=params, cv=3, scoring="accuracy", n_jobs=-1, verbose=2
)

# MLflow tracking
mlflow.set_experiment("RandomForest_GridSearch")

with mlflow.start_run():
    # Training
    grd.fit(X_train, y_train)

    # Best model
    best_model = grd.best_estimator_

    # Prediction
    y_pred = best_model.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)

    print("Best Parameters:", grd.best_params_)
    print("Best CV Score:", grd.best_score_)
    print("Test Accuracy:", accuracy)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Log parameters
    mlflow.log_params(grd.best_params_)

    # Log metrics
    mlflow.log_metric("best_cv_accuracy", grd.best_score_)
    mlflow.log_metric("test_accuracy", accuracy)

    train_df = X_train.copy()
    train_df["target"] = y_train

    train_df = mlflow.data.from_pandas(train_df)
    mlflow.log_input(train_df, "trainig")

    test_df = X_test.copy()
    test_df["target"] = y_test

    test_df = mlflow.data.from_pandas(test_df)
    mlflow.log_input(test_df, "testing ")

    mlflow.log_artifact(__file__)

    mlflow.sklearn.log_model(grd.best_estimator_, "Random_Forest")

    mlflow.set_tag("author", "PARMAR PARESH")

    # # Log model
    # mlflow.sklearn.log_model(
    #     best_model,
    #     name="random_forest_model",
    #     skops_trusted_types=["sklearn.tree._tree.Tree"],
    # )
