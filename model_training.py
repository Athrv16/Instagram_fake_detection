# model_training.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib
from config import *

class ModelTrainer:
    def __init__(self):
        self.models = {
            'Random Forest': RandomForestClassifier(random_state=RANDOM_STATE),
            'Logistic Regression': LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
            'Gradient Boosting': GradientBoostingClassifier(random_state=RANDOM_STATE),
            'SVM': SVC(random_state=RANDOM_STATE, probability=True)
        }
        self.trained_models = {}
        self.model_results = {}
    
    def split_data(self, X, y):
        """Split data into train, validation, and test sets"""
        print("Splitting data...")
        
        # First split: train + val vs test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, 
            test_size=TEST_SIZE, 
            random_state=RANDOM_STATE, 
            stratify=y
        )
        
        # Second split: train vs val
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, 
            test_size=VALIDATION_SIZE, 
            random_state=RANDOM_STATE, 
            stratify=y_train_val
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Validation set: {X_val.shape}")
        print(f"Test set: {X_test.shape}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train multiple models"""
        print("\nPHASE 5: MODEL DEVELOPMENT & TRAINING")
        print("-"*50)
        print("Training models...")
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train the model
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            
            # Make predictions
            train_pred = model.predict(X_train)
            val_pred = model.predict(X_val)
            
            # Calculate metrics
            train_accuracy = accuracy_score(y_train, train_pred)
            val_accuracy = accuracy_score(y_val, val_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            
            self.model_results[name] = {
                'train_accuracy': train_accuracy,
                'val_accuracy': val_accuracy,
                'cv_mean': cv_mean,
                'cv_std': cv_std,
                'model': model
            }
            
            print(f"{name} Results:")
            print(f"  Train Accuracy: {train_accuracy:.4f}")
            print(f"  Val Accuracy: {val_accuracy:.4f}")
            print(f"  CV Score: {cv_mean:.4f} (+/- {cv_std * 2:.4f})")
        
        print("\nModel training completed!")
        return self.trained_models, self.model_results
    
    def hyperparameter_tuning(self, X_train, y_train, best_model_name):
        """Perform hyperparameter tuning for the best model"""
        print(f"\nPerforming hyperparameter tuning for {best_model_name}...")
        
        if best_model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            base_model = RandomForestClassifier(random_state=RANDOM_STATE)
            
        elif best_model_name == 'Gradient Boosting':
            param_grid = {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
            base_model = GradientBoostingClassifier(random_state=RANDOM_STATE)
            
        elif best_model_name == 'Logistic Regression':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
            base_model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
            
        else:  # SVM
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            }
            base_model = SVC(random_state=RANDOM_STATE, probability=True)
        
        # Perform grid search
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def save_models(self):
        """Save trained models"""
        print("Saving models...")
        
        for name, model in self.trained_models.items():
            model_filename = f"{name.lower().replace(' ', '_')}_model.pkl"
            joblib.dump(model, os.path.join(MODELS_PATH, model_filename))
            print(f"Saved: {model_filename}")
        
        print("Models saved successfully!")

# Test function
if __name__ == "__main__":
    print("Model training module loaded successfully!")
