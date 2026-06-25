import sys
import os

print(f"Current Working Directory: {os.getcwd()}")
print(f"Python Path: {sys.path}")

try:
    from src.preprocess import DataPreprocessor
    print("Import DataPreprocessor: SUCCESS")
except Exception as e:
    print(f"Import DataPreprocessor: FAILED - {e}")

try:
    from src.train_model import train
    print("Import train: SUCCESS")
except Exception as e:
    print(f"Import train: FAILED - {e}")

try:
    import seaborn
    print("Import seaborn: SUCCESS")
except Exception as e:
    print(f"Import seaborn: FAILED - {e}")

try:
    import joblib
    print("Import joblib: SUCCESS")
except Exception as e:
    print(f"Import joblib: FAILED - {e}")
