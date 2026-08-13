import os
import sys
import numpy as np
import pandas as pd
import joblib
from dataclasses import dataclass
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

from src.exception import CustomException
from src.logger import logging


@dataclass
class ModelTrainerConfig:
    """Configuration for model training."""
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")
    model_report_file_path: str = os.path.join("artifacts", "model_report.txt")


class ModelTrainer:
    """
    Trains, evaluates, and selects the best model for attrition prediction.
    """
    
    def __init__(self, config: ModelTrainerConfig = None):
        """
        Initialize ModelTrainer with configuration.
        
        Args:
            config: ModelTrainerConfig object
        """
        self.config = config or ModelTrainerConfig()
        self.models = {}
        self.best_model = None
        self.model_names = []
        
    def initiate_model_trainer(self, train_array: np.ndarray, test_array: np.ndarray) -> str:
        """
        Main method to train multiple models, evaluate them, and save the best one.
        
        Args:
            train_array: Training data array (features + target)
            test_array: Test data array (features + target)
            
        Returns:
            str: Path to the saved best model
            
        Raises:
            CustomException: If training or evaluation fails
        """
        try:
            logging.info("Starting model training")
            
            # Split arrays into features and target
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test, y_test = test_array[:, :-1], test_array[:, -1]
            
            logging.info(f"Training data shape: X={X_train.shape}, y={y_train.shape}")
            logging.info(f"Test data shape: X={X_test.shape}, y={y_test.shape}")
            
            # Initialize models
            models = {
                'LogisticRegression': LogisticRegression(
                    class_weight='balanced',
                    max_iter=1000,
                    random_state=42
                ),
                'RandomForest': RandomForestClassifier(
                    n_estimators=100,
                    class_weight='balanced',
                    random_state=42,
                    n_jobs=-1
                ),
                'XGBoost': XGBClassifier(
                    n_estimators=100,
                    random_state=42,
                    scale_pos_weight=((y_train == 0).sum() / (y_train == 1).sum()),
                    verbose=0
                )
            }
            
            # Train and evaluate all models
            results = {}
            report_lines = ["=" * 80 + "\n"]
            report_lines.append("MODEL TRAINING AND EVALUATION REPORT\n")
            report_lines.append("=" * 80 + "\n\n")
            
            for name, model in models.items():
                logging.info(f"Training {name}...")
                
                # Train model
                model.fit(X_train, y_train)
                
                # Make predictions
                y_pred_train = model.predict(X_train)
                y_pred_test = model.predict(X_test)
                
                # Get prediction probabilities for ROC-AUC
                if hasattr(model, 'predict_proba'):
                    y_pred_proba_test = model.predict_proba(X_test)[:, 1]
                else:
                    y_pred_proba_test = model.decision_function(X_test)
                
                # Calculate metrics
                train_accuracy = accuracy_score(y_train, y_pred_train)
                test_accuracy = accuracy_score(y_test, y_pred_test)
                test_precision = precision_score(y_test, y_pred_test, zero_division=0)
                test_recall = recall_score(y_test, y_pred_test, zero_division=0)
                test_f1 = f1_score(y_test, y_pred_test, zero_division=0)
                test_roc_auc = roc_auc_score(y_test, y_pred_proba_test)
                
                results[name] = {
                    'model': model,
                    'train_accuracy': train_accuracy,
                    'test_accuracy': test_accuracy,
                    'precision': test_precision,
                    'recall': test_recall,
                    'f1_score': test_f1,
                    'roc_auc': test_roc_auc,
                    'y_pred': y_pred_test,
                    'y_pred_proba': y_pred_proba_test
                }
                
                logging.info(f"{name} - Test Accuracy: {test_accuracy:.4f}, ROC-AUC: {test_roc_auc:.4f}")
                
                # Generate report section for this model
                report_lines.append(f"\n{name}\n")
                report_lines.append("-" * 40 + "\n")
                report_lines.append(f"Train Accuracy:  {train_accuracy:.4f}\n")
                report_lines.append(f"Test Accuracy:   {test_accuracy:.4f}\n")
                report_lines.append(f"Precision:       {test_precision:.4f}\n")
                report_lines.append(f"Recall:          {test_recall:.4f}\n")
                report_lines.append(f"F1-Score:        {test_f1:.4f}\n")
                report_lines.append(f"ROC-AUC:         {test_roc_auc:.4f}\n")
                report_lines.append(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred_test)}\n")
                report_lines.append(f"\nClassification Report:\n{classification_report(y_test, y_pred_test)}\n")
                
                self.models[name] = results[name]
            
            # Select best model based on ROC-AUC
            best_model_name = max(results, key=lambda x: results[x]['roc_auc'])
            self.best_model = results[best_model_name]['model']
            best_roc_auc = results[best_model_name]['roc_auc']
            
            logging.info(f"Best model selected: {best_model_name} with ROC-AUC: {best_roc_auc:.4f}")
            
            # Add summary to report
            report_lines.append("\n" + "=" * 80 + "\n")
            report_lines.append("SUMMARY\n")
            report_lines.append("=" * 80 + "\n\n")
            report_lines.append(f"Best Model: {best_model_name}\n")
            report_lines.append(f"Best ROC-AUC Score: {best_roc_auc:.4f}\n")
            
            # Create comparison table
            report_lines.append("\nModel Comparison (sorted by ROC-AUC):\n")
            report_lines.append("-" * 80 + "\n")
            report_lines.append(f"{'Model':<25} {'Train Acc':<12} {'Test Acc':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'ROC-AUC':<12}\n")
            report_lines.append("-" * 80 + "\n")
            
            for model_name in sorted(results.keys(), key=lambda x: results[x]['roc_auc'], reverse=True):
                result = results[model_name]
                report_lines.append(
                    f"{model_name:<25} {result['train_accuracy']:<12.4f} {result['test_accuracy']:<12.4f} "
                    f"{result['precision']:<12.4f} {result['recall']:<12.4f} {result['f1_score']:<12.4f} {result['roc_auc']:<12.4f}\n"
                )
            
            # Save model
            os.makedirs(os.path.dirname(self.config.trained_model_file_path), exist_ok=True)
            joblib.dump(self.best_model, self.config.trained_model_file_path)
            
            logging.info(f"Best model saved to {self.config.trained_model_file_path}")
            
            # Save report
            os.makedirs(os.path.dirname(self.config.model_report_file_path), exist_ok=True)
            with open(self.config.model_report_file_path, 'w') as f:
                f.writelines(report_lines)
            
            logging.info(f"Model report saved to {self.config.model_report_file_path}")
            
            return self.config.trained_model_file_path
            
        except Exception as e:
            raise CustomException(e, sys)
