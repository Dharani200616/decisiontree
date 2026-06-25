from src.train_model import train
from src.visualize import visualize_results, plot_learning_curve
import os
# pyrefly: ignore [missing-import]
import joblib
import pandas as pd

def main():
    print("=== Starting Advanced Decision Tree Pipeline ===\n")
    
    # 1. Train and tune model
    best_model, X_test, y_test, target_names = train()
    
    # 2. Get feature names
    data_path = os.path.join('data', 'iris.csv')
    df = pd.read_csv(data_path)
    feature_names = df.columns[:-1]
    
    # 3. Visualize
    print("\n=== Generating Visualizations ===")
    visualize_results(best_model, X_test, y_test, target_names, feature_names)
    
    # 4. Generate Accuracy Graph (Learning Curve)
    data_path = os.path.join('data', 'iris.csv')
    # pyrefly: ignore [missing-import]
    from src.preprocess import DataPreprocessor
    preprocessor = DataPreprocessor(data_path)
    preprocessor.load_data()
    X_train, _, y_train, _ = preprocessor.split_data(target_column='species')
    plot_learning_curve(best_model, X_train, y_train)
    
    print("\n=== Pipeline Complete! ===")
    print("Check 'images/' folder for plots and 'output/' for the model.")

if __name__ == "__main__":
    # Ensure we are in the project root
    if os.path.basename(os.getcwd()) != 'decision-tree-project':
        print("Please run this script from the 'decision-tree-project' root directory.")
    else:
        main()
