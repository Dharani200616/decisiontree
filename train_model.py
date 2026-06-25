# pyrefly: ignore [missing-import]
import argparse
import joblib
import os
import time
import logging
import json
from datetime import datetime
from typing import Tuple, Dict, Any, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from src.preprocess import DataPreprocessor

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a classification model on Iris dataset")
    parser.add_argument('--data', type=str, default='data/iris.csv',
                        help='Path to the Iris dataset CSV file')
    parser.add_argument('--model-type', type=str, choices=['dt', 'rf'], default='dt',
                        help='Model to train: Decision Tree (dt) or Random Forest (rf)')
    parser.add_argument('--output-dir', type=str, default='output',
                        help='Directory to save model and results')
    parser.add_argument('--cv-folds', type=int, default=5,
                        help='Number of cross-validation folds')
    parser.add_argument('--target', type=str, default='species',
                        help='Name of the target column')
    parser.add_argument('--random-seed', type=int, default=42,
                        help='Random seed for reproducibility')
    return parser.parse_args()

def get_param_grid(model_type: str) -> Dict[str, List[Any]]:
    """Define hyperparameter grids for different models."""
    if model_type == 'dt':
        return {
            'criterion': ['gini', 'entropy'],
            'max_depth': [None, 3, 5, 10],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'ccp_alpha': [0.0, 0.01, 0.02]
        }
    elif model_type == 'rf':
        return {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

def create_model(model_type: str, random_state: int):
    """Instantiate the base model."""
    if model_type == 'dt':
        return DecisionTreeClassifier(random_state=random_state)
    elif model_type == 'rf':
        return RandomForestClassifier(random_state=random_state, n_jobs=-1)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

def plot_confusion_matrix(y_true, y_pred, target_names: List[str], save_path: str):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")

def plot_feature_importance(model, feature_names: List[str], save_path: str):
    """Plot feature importance if model supports it."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        plt.figure(figsize=(10, 6))
        plt.title('Feature Importances')
        plt.bar(range(len(importances)), importances[indices])
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        logger.info(f"Feature importance plot saved to {save_path}")
    else:
        logger.warning("Model does not provide feature importances, skipping plot.")

def train(args: Optional[argparse.Namespace] = None) -> Tuple[Any, pd.DataFrame, pd.Series, List[str]]:
    """Main training pipeline with hyperparameter tuning and evaluation."""
    if args is None:
        # Create default args if none provided
        args = argparse.Namespace(
            data='data/iris.csv',
            model_type='dt',
            output_dir='output',
            cv_folds=5,
            target='species',
            random_seed=42
        )
    
    # 1. Load and preprocess data
    logger.info(f"Loading data from {args.data}")
    if not os.path.exists(args.data):
        raise FileNotFoundError(f"Data file not found: {args.data}")
    
    preprocessor = DataPreprocessor(args.data)
    preprocessor.load_data()
    preprocessor.clean_data()
    X_train, X_test, y_train, y_test = preprocessor.split_data(target_column=args.target)
    target_names = preprocessor.get_target_names()
    # Get feature names (excluding target)
    all_features = preprocessor.get_feature_names()
    feature_names = [f for f in all_features if f != args.target]

    logger.info(f"Training set size: {X_train.shape[0]} samples")
    logger.info(f"Test set size: {X_test.shape[0]} samples")
    logger.info(f"Features: {list(feature_names)}")

    # 2. Create output directory with timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, f"{args.model_type}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    # 3. Setup model and hyperparameter tuning
    base_model = create_model(args.model_type, args.random_seed)
    param_grid = get_param_grid(args.model_type)
    cv_strategy = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_seed)

    logger.info(f"Starting GridSearchCV for {args.model_type.upper()} with {args.cv_folds}-fold CV")
    grid_search = GridSearchCV(base_model, param_grid, cv=cv_strategy,
                               scoring='accuracy', n_jobs=-1, verbose=1)
    
    start_time = time.time()
    grid_search.fit(X_train, y_train)
    elapsed = time.time() - start_time
    logger.info(f"GridSearch completed in {elapsed:.2f} seconds")

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    logger.info(f"Best parameters: {best_params}")

    # 4. Cross-validation score of best model on training data
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=cv_strategy, scoring='accuracy')
    logger.info(f"Training CV accuracy: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

    # 5. Evaluation on test set
    y_pred = best_model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    logger.info(f"Test accuracy: {test_acc:.4f}")

    # 6. Detailed classification report
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    logger.info("\nClassification Report:\n" + classification_report(y_test, y_pred, target_names=target_names))

    # 7. Save results
    # Save model
    model_path = os.path.join(run_dir, 'model.pkl')
    joblib.dump(best_model, model_path)
    logger.info(f"Model saved to {model_path}")

    # Save metrics as JSON
    metrics = {
        'best_params': best_params,
        'train_cv_mean_accuracy': float(np.mean(cv_scores)),
        'train_cv_std_accuracy': float(np.std(cv_scores)),
        'test_accuracy': float(test_acc),
        'training_time_seconds': elapsed,
        'classification_report': report
    }
    metrics_path = os.path.join(run_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"Metrics saved to {metrics_path}")

    # 8. Generate plots
    cm_path = os.path.join(run_dir, 'confusion_matrix.png')
    plot_confusion_matrix(y_test, y_pred, target_names, cm_path)

    fi_path = os.path.join(run_dir, 'feature_importance.png')
    plot_feature_importance(best_model, feature_names, fi_path)

    # 9. Save a simple text summary
    summary_path = os.path.join(run_dir, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Model: {args.model_type.upper()}\n")
        f.write(f"Best parameters: {best_params}\n")
        f.write(f"Test accuracy: {test_acc:.4f}\n")
        f.write(f"Training CV accuracy: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}\n")
        f.write(f"Training time: {elapsed:.2f} seconds\n")
    logger.info(f"Summary saved to {summary_path}")

    return best_model, X_test, y_test, target_names

def main():
    args = parse_args()
    try:
        train(args)
    except Exception as e:
        logger.exception(f"Training failed: {e}")
        raise

if __name__ == "__main__":
    main()