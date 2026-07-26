import argparse
import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)

# ── CLI Arguments ──────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--n_estimators',      type=int,   default=100)
parser.add_argument('--max_depth',         type=float, default=10)
parser.add_argument('--min_samples_split', type=int,   default=2)
parser.add_argument('--min_samples_leaf',  type=int,   default=1)
parser.add_argument('--test_size',         type=float, default=0.2)
parser.add_argument('--random_state',      type=int,   default=42)
args = parser.parse_args()

max_depth = int(args.max_depth) if args.max_depth != -1 else None

# ── MLflow Setup ───────────────────────────────────────────────────────────────
tracking_uri = os.environ.get('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000/')
mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("Breast-Cancer-CI")

# ── Load Data ──────────────────────────────────────────────────────────────────
DATA_PATH = os.path.join(os.path.dirname(__file__), 'breast_cancer_preprocessing.csv')
df = pd.read_csv(DATA_PATH)
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=args.test_size,
    random_state=args.random_state,
    stratify=y
)

# ── Train + Log ────────────────────────────────────────────────────────────────
with mlflow.start_run():
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_state
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    roc  = roc_auc_score(y_test, y_prob)

    # Log params
    mlflow.log_param("n_estimators",      args.n_estimators)
    mlflow.log_param("max_depth",         max_depth)
    mlflow.log_param("min_samples_split", args.min_samples_split)
    mlflow.log_param("min_samples_leaf",  args.min_samples_leaf)
    mlflow.log_param("test_size",         args.test_size)
    mlflow.log_param("random_state",      args.random_state)

    # Log metrics
    mlflow.log_metric("accuracy",  acc)
    mlflow.log_metric("precision", prec)
    mlflow.log_metric("recall",    rec)
    mlflow.log_metric("f1_score",  f1)
    mlflow.log_metric("roc_auc",   roc)

    # Confusion matrix artifact
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    cm_path = 'training_confusion_matrix.png'
    fig.savefig(cm_path)
    plt.close(fig)
    mlflow.log_artifact(cm_path)

    # Log model
    mlflow.sklearn.log_model(model, "model")

    run_id = mlflow.active_run().info.run_id
    print(f"\n=== Training Complete ===")
    print(f"Run ID   : {run_id}")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc:.4f}")

    # Save run_id to file (untuk di-artifact-kan ke GitHub)
    with open('latest_run_id.txt', 'w') as f:
        f.write(run_id)
    mlflow.log_artifact('latest_run_id.txt')
