# model_evaluation.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix, 
                           accuracy_score, roc_auc_score, roc_curve, auc)
from config import *
from utils import save_data

class ModelEvaluator:
    def __init__(self):
        self.test_results = {}
    
    def evaluate_models(self, trained_models, X_test, y_test):
        """Evaluate all trained models on test set"""
        print("\nPHASE 6: MODEL EVALUATION & SELECTION")
        print("-"*50)
        print("Evaluating models on test set...")
        
        for name, model in trained_models.items():
            print(f"\nEvaluating {name}...")
            
            # Make predictions
            test_pred = model.predict(X_test)
            test_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else test_pred
            
            # Calculate metrics
            test_accuracy = accuracy_score(y_test, test_pred)
            test_auc = roc_auc_score(y_test, test_pred_proba)
            
            # Classification report
            class_report = classification_report(y_test, test_pred, output_dict=True)
            
            self.test_results[name] = {
                'accuracy': test_accuracy,
                'auc': test_auc,
                'predictions': test_pred,
                'probabilities': test_pred_proba,
                'classification_report': class_report,
                'classification_report_str': classification_report(y_test, test_pred)
            }
            
            print(f"{name} Test Results:")
            print(f"  Accuracy: {test_accuracy:.4f}")
            print(f"  AUC: {test_auc:.4f}")
            print(f"  Precision (Fake): {class_report['1']['precision']:.4f}")
            print(f"  Recall (Fake): {class_report['1']['recall']:.4f}")
            print(f"  F1-Score (Fake): {class_report['1']['f1-score']:.4f}")
        
        # Find best model
        best_model_name = max(self.test_results.keys(), key=lambda x: self.test_results[x]['accuracy'])
        print(f"\nBest Model: {best_model_name}")
        print(f"Best Accuracy: {self.test_results[best_model_name]['accuracy']:.4f}")
        
        return self.test_results, best_model_name
    
    def analyze_feature_importance(self, best_model, feature_names, model_name):
        """Analyze and visualize feature importance"""
        print(f"\nAnalyzing feature importance for {model_name}...")
        
        if hasattr(best_model, 'feature_importances_'):
            # Create feature importance dataframe
            feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("Top 10 Most Important Features:")
            print(feature_importance.head(10))
            
            # Visualize feature importance
            plt.figure(figsize=(12, 8))
            top_features = feature_importance.head(15)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Importance')
            plt.title(f'Top 15 Feature Importances - {model_name}')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(os.path.join(VISUALIZATIONS_PATH, f'feature_importance_{model_name.lower().replace(" ", "_")}.png'), 
                       dpi=300, bbox_inches='tight')
            plt.show()
            
            # Save feature importance
            feature_importance.to_csv(os.path.join(DATA_PROCESSED_PATH, 'feature_importance.csv'), index=False)
            
            return feature_importance
        else:
            print(f"Feature importance not available for {model_name}")
            return None
    
    def create_visualizations(self, y_test, trained_models):
        """Create comprehensive visualizations"""
        print("\nCreating visualizations...")
        
        # 1. Model Comparison
        model_comparison = pd.DataFrame({
            'Model': list(self.test_results.keys()),
            'Accuracy': [self.test_results[model]['accuracy'] for model in self.test_results.keys()],
            'AUC': [self.test_results[model]['auc'] for model in self.test_results.keys()]
        })
        
        plt.figure(figsize=(15, 6))
        
        # Accuracy comparison
        plt.subplot(1, 3, 1)
        bars = plt.bar(model_comparison['Model'], model_comparison['Accuracy'], color='skyblue')
        plt.title('Model Accuracy Comparison')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45)
        for bar, acc in zip(bars, model_comparison['Accuracy']):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                     f'{acc:.3f}', ha='center', va='bottom')
        
        # AUC comparison
        plt.subplot(1, 3, 2)
        bars = plt.bar(model_comparison['Model'], model_comparison['AUC'], color='lightcoral')
        plt.title('Model AUC Comparison')
        plt.ylabel('AUC Score')
        plt.xticks(rotation=45)
        for bar, auc_score in zip(bars, model_comparison['AUC']):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                     f'{auc_score:.3f}', ha='center', va='bottom')
        
        # Combined comparison
        plt.subplot(1, 3, 3)
        x = np.arange(len(model_comparison))
        width = 0.35
        plt.bar(x - width/2, model_comparison['Accuracy'], width, label='Accuracy', color='skyblue')
        plt.bar(x + width/2, model_comparison['AUC'], width, label='AUC', color='lightcoral')
        plt.xlabel('Models')
        plt.ylabel('Score')
        plt.title('Model Performance Comparison')
        plt.xticks(x, model_comparison['Model'], rotation=45)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(VISUALIZATIONS_PATH, 'model_comparison.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. ROC Curves
        plt.figure(figsize=(10, 8))
        for name, model in trained_models.items():
            fpr, tpr, _ = roc_curve(y_test, self.test_results[name]['probabilities'])
            auc_score = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc_score:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(VISUALIZATIONS_PATH, 'roc_curves.png'), dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save model comparison results
        model_comparison.to_csv(os.path.join(DATA_PROCESSED_PATH, 'model_comparison_results.csv'), index=False)
        
        return model_comparison
    
    def create_confusion_matrices(self, y_test):
        """Create confusion matrices for all models"""
        print("Creating confusion matrices...")
        
        n_models = len(self.test_results)
        cols = 2
        rows = (n_models + 1) // 2
        
        fig, axes = plt.subplots(rows, cols, figsize=(12, 4*rows))
        if n_models == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.reshape(1, -1)
        
        axes = axes.flatten()
        
        for i, (name, results) in enumerate(self.test_results.items()):
            cm = confusion_matrix(y_test, results['predictions'])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['Genuine', 'Fake'], 
                       yticklabels=['Genuine', 'Fake'],
                       ax=axes[i])
            axes[i].set_title(f'Confusion Matrix - {name}')
            axes[i].set_ylabel('True Label')
            axes[i].set_xlabel('Predicted Label')
        
        # Hide extra subplots
        for i in range(n_models, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(VISUALIZATIONS_PATH, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
        plt.show()

# Test function
if __name__ == "__main__":
    print("Model evaluation module loaded successfully!")


from model_evaluation import ModelEvaluator

def main():
    """Main function to run the analysis"""
    print("Starting Instagram Fake Account Detection Analysis")
    print("="*60)
    
    # Previous phases...
    df = load_data(os.path.join(DATA_RAW_PATH, 'instagram_dataset.csv'))
    
    if df is not None:
        # Data exploration and preprocessing
        print_dataset_info(df)
        perform_eda(df)
        
        preprocessor = DataPreprocessor()
        X, y = preprocessor.preprocess_data(df)
        
        # Model training
        trainer = ModelTrainer()
        X_train, X_val, X_test, y_train, y_val, y_test = trainer.split_data(X, y)
        X_train_scaled, X_val_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_val, X_test)
        trained_models, model_results = trainer.train_models(X_train_scaled, y_train, X_val_scaled, y_val)
        
        # Model evaluation
        evaluator = ModelEvaluator()
        test_results, best_model_name = evaluator.evaluate_models(trained_models, X_test_scaled, y_test)
        
        # Feature importance analysis
        best_model = trained_models[best_model_name]
        feature_importance = evaluator.analyze_feature_importance(best_model, X.columns, best_model_name)
        
        # Create visualizations
        model_comparison = evaluator.create_visualizations(y_test, trained_models)
        evaluator.create_confusion_matrices(y_test)
        
        # Hyperparameter tuning for best model
        best_tuned_model = trainer.hyperparameter_tuning(X_train_scaled, y_train, best_model_name)
        
        # Save final results
        trainer.save_models()
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        return {
            'dataset': df,
            'best_model': best_model,
            'best_tuned_model': best_tuned_model,
            'test_results': test_results,
            'feature_importance': feature_importance,
            'model_comparison': model_comparison
        }
    
    else:
        return None


# model_evaluation.py
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

def plot_confusion_matrix(y_true, y_pred, model_name='Model', save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Genuine', 'Fake'],
                yticklabels=['Genuine', 'Fake'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_roc_curve(y_true, y_proba, model_name='Model', save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,4))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc='lower right')
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
