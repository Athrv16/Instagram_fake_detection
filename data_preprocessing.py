# data_preprocessing.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from config import *
from utils import save_data

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        print("Handling missing values...")
        
        # Check missing values
        missing_summary = df.isnull().sum()
        print("Missing values per column:")
        print(missing_summary[missing_summary > 0])
        
        # Create a copy
        df_processed = df.copy()
        
        # Fill numerical columns with median
        numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if col != 'fake':  # Don't fill target variable
                df_processed[col].fillna(df_processed[col].median(), inplace=True)
        
        # Fill categorical columns with mode
        categorical_cols = df_processed.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df_processed[col].mode().empty:
                df_processed[col].fillna('Unknown', inplace=True)
            else:
                df_processed[col].fillna(df_processed[col].mode()[0], inplace=True)
        
        print("Missing values handled.")
        return df_processed
    
    def create_features(self, df):
        """Create new engineered features"""
        print("Creating new features...")
        
        # Follower-to-following ratio
        if 'followers' in df.columns and 'following' in df.columns:
            df['follower_following_ratio'] = df['followers'] / (df['following'] + 1)
            print("Created: follower_following_ratio")
        
        # Engagement rate
        if 'posts' in df.columns and 'followers' in df.columns:
            df['engagement_rate'] = df['posts'] / (df['followers'] + 1)
            print("Created: engagement_rate")
        
        # Posts per follower
        if 'posts' in df.columns and 'followers' in df.columns:
            df['posts_per_follower'] = df['posts'] / (df['followers'] + 1)
            print("Created: posts_per_follower")
        
        print("Feature engineering complete.")
        return df
    
    def encode_categorical_variables(self, df):
        """Encode categorical variables"""
        print("Encoding categorical variables...")
        
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            if col != 'fake':  # Don't encode target if it's categorical
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
                print(f"Encoded: {col}")
        
        print("Categorical encoding complete.")
        return df
    
    def scale_features(self, X_train, X_val=None, X_test=None):
        """Scale numerical features"""
        print("Scaling features...")
        
        # Fit scaler on training data
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        
        results = [X_train_scaled]
        
        # Transform validation and test sets if provided
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            X_val_scaled = pd.DataFrame(X_val_scaled, columns=X_val.columns, index=X_val.index)
            results.append(X_val_scaled)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
            results.append(X_test_scaled)
        
        print("Feature scaling complete.")
        return results if len(results) > 1 else results[0]
    
    def preprocess_data(self, df):
        """Complete preprocessing pipeline"""
        print("\nPHASE 4: DATA PREPROCESSING & FEATURE ENGINEERING")
        print("-"*50)
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Create new features
        df = self.create_features(df)
        
        # Encode categorical variables
        df = self.encode_categorical_variables(df)
        
        # Separate features and target
        if 'fake' in df.columns:
            X = df.drop('fake', axis=1)
            y = df['fake']
        else:
            X = df
            y = None
            print("Warning: 'fake' column not found. Treating as feature-only dataset.")
        
        print(f"Features shape: {X.shape}")
        if y is not None:
            print(f"Target shape: {y.shape}")
        
        # Save processed data
        save_data(df, os.path.join(DATA_PROCESSED_PATH, 'processed_dataset.csv'))
        
        return X, y

# Test function
def test_preprocessing():
    """Test preprocessing functions"""
    # This would be called from main.py
    pass

if __name__ == "__main__":
    test_preprocessing()
