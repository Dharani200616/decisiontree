# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import plot_tree
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import learning_curve
import numpy as np
import os
# pyrefly: ignore [missing-import]
import joblib
import pandas as pd
from src.preprocess import DataPreprocessor

def visualize_results(model, X_test, y_test, target_names, feature_names):
    # Ensure images directory exists
    if not os.path.exists('images'):
        os.makedirs('images')
    
    # 1. Plot Decision Tree
    plt.figure(figsize=(20, 10))
    plot_tree(model, 
              feature_names=feature_names, 
              class_names=target_names, 
              filled=True, 
              rounded=True, 
              fontsize=12)
    plt.title("Decision Tree Visualization")
    tree_path = os.path.join('images', 'tree_visualization.png')
    plt.savefig(tree_path)
    print(f"Tree visualization saved to {tree_path}")
    
    # Show graph automatically
    if os.name == 'nt':
        os.startfile(tree_path)
    
    plt.close()

    # 2. Plot Confusion Matrix
    plt.figure(figsize=(8, 6))
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    disp.plot(cmap='Blues', values_format='d')
    plt.title("Confusion Matrix")
    cm_path = os.path.join('images', 'confusion_matrix.png')
    plt.savefig(cm_path)
    print(f"Confusion matrix saved to {cm_path}")
    
    # Show graph automatically
    if os.name == 'nt':
        os.startfile(cm_path)
        
    plt.close()

    # 3. Feature Importance
    plt.figure(figsize=(10, 6))
    importances = model.feature_importances_
    feat_importances = pd.Series(importances, index=feature_names)
    feat_importances.nlargest(10).plot(kind='barh', color='teal')
    plt.title("Feature Importance")
    plt.xlabel("Importance Score")
    feat_path = os.path.join('images', 'feature_importance.png')
    plt.savefig(feat_path)
    print(f"Feature importance graph saved to {feat_path}")
    
    # Show graph automatically
    if os.name == 'nt':
        os.startfile(feat_path)
        
    plt.close()

def plot_learning_curve(model, X, y):
    # 4. Learning Curve (Accuracy Graph)
    plt.figure(figsize=(10, 6))
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=5, scoring='accuracy', n_jobs=-1, 
        train_sizes=np.linspace(0.1, 1.0, 5)
    )
    
    train_mean = np.mean(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    
    plt.plot(train_sizes, train_mean, 'o-', color="r", label="Training score")
    plt.plot(train_sizes, test_mean, 'o-', color="g", label="Cross-validation score")
    
    plt.title("Learning Curve (Accuracy Graph)")
    plt.xlabel("Training Examples")
    plt.ylabel("Accuracy Score")
    plt.legend(loc="best")
    plt.grid()
    
    acc_path = os.path.join('images', 'accuracy_graph.png')
    plt.savefig(acc_path)
    print(f"Accuracy graph saved to {acc_path}")
    
    # Show graph automatically
    if os.name == 'nt':
        os.startfile(acc_path)
        
    plt.close()

if __name__ == "__main__":
    # For testing independently
    data_path = os.path.join('data', 'iris.csv')
    preprocessor = DataPreprocessor(data_path)
    df = preprocessor.load_data()
    X_train, X_test, y_train, y_test = preprocessor.split_data(target_column='species')
    
    model_path = os.path.join('output', 'model.pkl')
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        visualize_results(model, X_test, y_test, preprocessor.get_target_names(), df.columns[:-1])
        plot_learning_curve(model, X_train, y_train)
    else:
        print("Model not found. Please run train_model.py first.")
