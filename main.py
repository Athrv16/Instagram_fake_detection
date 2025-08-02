# main.py

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import *
from utils import *
from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer
from model_evaluation import ModelEvaluator, plot_confusion_matrix, plot_roc_curve

def main():
    print("Starting Instagram Fake Account Detection Analysis")
    print("="*60)

    # 1. Load data
    df = load_data(os.path.join(DATA_RAW_PATH, 'test.csv'))
    if df is None:
        print("Failed to load data.")
        return

    print_dataset_info(df)

    print_dataset_info(df)
    
        # Perform EDA (will save charts in visualizations/)
    # perform_eda function is missing; define or import it
    # Example placeholder definition:
    def perform_eda(dataframe):
        print("Performing EDA...")
        # Add EDA logic here (e.g., visualizations, statistics)

    perform_eda(df)
    

    # 3. Preprocessing
    preprocessor = DataPreprocessor()
    X, y = preprocessor.preprocess_data(df)

    # 4. Train-test split and scaling
    trainer = ModelTrainer()
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.split_data(X, y)
    X_train_scaled, X_val_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_val, X_test)

    # 5. Model training
    trained_models, model_results = trainer.train_models(X_train_scaled, y_train, X_val_scaled, y_val)
    trainer.save_models()

    # 6. Model evaluation and best model selection
    evaluator = ModelEvaluator()
    test_results, best_model_name = evaluator.evaluate_models(trained_models, X_test_scaled, y_test)

    # Retrieve best model and predictions for plotting
    best_model = trained_models[best_model_name]
    y_pred = best_model.predict(X_test_scaled)
    y_proba = best_model.predict_proba(X_test_scaled)[:, 1] if hasattr(best_model, "predict_proba") else y_pred

    # Ensure visualizations/ exists
    os.makedirs(VISUALIZATIONS_PATH, exist_ok=True)

    # 7. Plot and save confusion matrix and ROC curve for best model
    plot_confusion_matrix(y_test, y_pred, model_name=best_model_name,
                         save_path=os.path.join(VISUALIZATIONS_PATH, f'confusion_matrix_{best_model_name}.png'))
    plot_roc_curve(y_test, y_proba, model_name=best_model_name,
                   save_path=os.path.join(VISUALIZATIONS_PATH, f'roc_curve_{best_model_name}.png'))

    # 8. Full model and feature visualization suite
    evaluator.analyze_feature_importance(best_model, X.columns, best_model_name)
    evaluator.create_visualizations(y_test, trained_models)
    evaluator.create_confusion_matrices(y_test)

    print("\n" + "="*60)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("Charts saved in:", VISUALIZATIONS_PATH)

if __name__ == "__main__":
    main()
