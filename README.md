# 🌳 Random Forest Hyperparameter Tuning with MLflow

A Machine Learning project demonstrating **Random Forest Classification, Hyperparameter Optimization using GridSearchCV, and Experiment Tracking with MLflow**.

This project uses the Breast Cancer Wisconsin dataset from Scikit-learn to train, optimize, evaluate, and track a Random Forest Classifier.

## 🚀 Project Overview

The main objective is to build an ML workflow that combines hyperparameter tuning with MLflow experiment tracking.

### Key Features

- Random Forest Classification
- Hyperparameter Tuning using GridSearchCV
- 3-Fold Cross-Validation
- Model Evaluation and Performance Metrics
- MLflow Experiment Tracking
- Hyperparameter Logging
- Metrics Logging
- Training and Testing Dataset Tracking
- Model Logging and Artifact Management
- MLflow UI for Experiment Visualization

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Scikit-learn | Machine Learning |
| Pandas | Data Manipulation |
| NumPy | Numerical Computing |
| GridSearchCV | Hyperparameter Optimization |
| MLflow | Experiment Tracking |
| Matplotlib | Data Visualization |
| Seaborn | Confusion Matrix Visualization |

## 📂 Project Structure

```text
RandomForest-MLflow/
│
├── hypertuning.py
├── requirements.txt
├── README.md
│
├── artifacts/
│   └── model/
│
└── confusion_matrix.png
```

*Note: The artifacts folder and confusion matrix are optional outputs depending on your implementation.*

## 📊 Dataset

**Breast Cancer Wisconsin Dataset**

- Source: Scikit-learn
- Task: Binary Classification
- Features: 30 numerical features
- Target: Malignant / Benign
- Train-Test Split: 80:20

## ⚙️ Hyperparameter Tuning

GridSearchCV is used to find the best Random Forest parameters.

```python
params = {
    "n_estimators": [50, 100],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt"]
}
```

### Parameters Explained

| Parameter | Description |
|---|---|
| n_estimators | Number of decision trees |
| max_depth | Maximum depth of each tree |
| min_samples_split | Minimum samples required to split a node |
| min_samples_leaf | Minimum samples required at a leaf |
| max_features | Number of features considered for each split |

**GridSearchCV Configuration:**

- Cross-validation: 3-Fold
- Scoring: Accuracy
- Parallel Processing: `n_jobs=-1`
- Hyperparameter combinations: 24
- Total model fits: 72

## 📈 Model Evaluation

The model is evaluated using:

- Accuracy Score
- Classification Report
- Best Cross-Validation Accuracy
- Test Accuracy

## 🔬 MLflow Experiment Tracking

MLflow tracks the complete model training experiment.

### Logged Parameters

- n_estimators
- max_depth
- min_samples_split
- min_samples_leaf
- max_features
- random_state
- test_size
- cv

### Logged Metrics

- best_cv_accuracy
- test_accuracy

### Logged Datasets

- Training Dataset
- Testing Dataset

### Logged Artifacts

- Trained Random Forest Model
- Experiment Artifacts

## 🖥️ Run MLflow UI

Start the MLflow tracking server:

```bash
mlflow server --host 127.0.0.1 --port 5000
```

Set the tracking URI in Python:

```python
mlflow.set_tracking_uri("http://127.0.0.1:5000")
```

Open MLflow UI:

```text
http://127.0.0.1:5000
```

## 💻 Installation and Usage

### 1. Clone Repository

```bash
git clone https://github.com/PareshParmar716/RandomForest-MLflow.git
```

### 2. Navigate to Project

```bash
cd RandomForest-MLflow
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run Project

```bash
python hypertuning.py
```

## 📦 Requirements

Create a `requirements.txt` file:

```text
mlflow
scikit-learn
pandas
numpy
matplotlib
seaborn
```

## 🎯 Learning Outcomes

Through this project, I learned:

- How Random Forest works for classification.
- How to perform hyperparameter optimization.
- How GridSearchCV evaluates different parameter combinations.
- How to use cross-validation.
- How to track machine learning experiments using MLflow.
- How to log parameters, metrics, datasets, and models.
- How to manage machine learning experiments.

## 👨‍💻 Author

**Paresh Parmar**

Aspiring AI/ML Engineer | Python Developer | Machine Learning | Deep Learning | MLOps

- GitHub: [@PareshParmar716](https://github.com/PareshParmar716)

---

⭐ If you find this project useful, consider giving it a star!

**Building Real-World Machine Learning Projects 🚀**
