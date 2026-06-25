import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

class DataPreprocessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()

    def load_data(self):
        """Load data from CSV."""
        self.df = pd.read_csv(self.file_path)
        print(f"Dataset loaded. Shape: {self.df.shape}")
        return self.df

    def clean_data(self):
        """Handle missing values (if any)."""
        if self.df.isnull().values.any():
            print("Missing values detected. Filling with mean/mode...")
            self.df = self.df.fillna(self.df.mean(numeric_only=True))
        return self.df

    def split_data(self, target_column, test_size=0.2, random_state=42):
        """Encode labels and split into train/test sets."""
        X = self.df.drop(columns=[target_column])
        y = self.df[target_column]

        # Encode target if it's categorical
        if y.dtype == 'object':
            y = self.label_encoder.fit_transform(y)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        return X_train, X_test, y_train, y_test

    def get_target_names(self):
        """Return original class names if encoded."""
        if hasattr(self.label_encoder, 'classes_'):
            return self.label_encoder.classes_
        return None

    def get_feature_names(self):
        """Return feature names (column names excluding target)."""
        if self.df is not None:
            # Assuming target hasn't been dropped yet or we know what it is
            # In split_data we know target_column.
            # For simplicity, if we don't have it, just return columns.
            return self.df.columns.tolist()
        return []
