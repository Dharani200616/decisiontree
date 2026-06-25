# pyrefly: ignore [missing-import]
import joblib
import numpy as np
import os

def predict_species(features):
    """
    Predict species from feature list [sepal_length, sepal_width, petal_length, petal_width]
    """
    model_path = os.path.join('output', 'model.pkl')
    
    if not os.path.exists(model_path):
        return "Error: Model file not found. Please run train_model.py first."
    
    model = joblib.load(model_path)
    
    # Class names for Iris
    classes = ['setosa', 'versicolor', 'virginica']
    
    # Reshape features for prediction
    features = np.array(features).reshape(1, -1)
    
    prediction = model.predict(features)
    predicted_class = classes[prediction[0]]
    
    return predicted_class

if __name__ == "__main__":
    print("--- Iris Species Predictor ---")
    try:
        sl = float(input("Enter Sepal Length: "))
        sw = float(input("Enter Sepal Width: "))
        pl = float(input("Enter Petal Length: "))
        pw = float(input("Enter Petal Width: "))
        
        result = predict_species([sl, sw, pl, pw])
        print(f"\nPredicted Species: {result}")
    except ValueError:
        print("Invalid input. Please enter numerical values.")
    except Exception as e:
        print(f"An error occurred: {e}")
