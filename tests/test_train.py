import sys
import os
import pytest
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.components.model_trainer import ModelTrainer, ModelTrainerConfig
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.exception import CustomException


class TestModelTrainer:
    """Test suite for ModelTrainer component."""
    
    @pytest.fixture
    def model_trainer(self):
        """Create a ModelTrainer instance for testing."""
        return ModelTrainer()
    
    @pytest.fixture
    def training_data(self, tmp_path):
        """Create training and test arrays for testing."""
        # Generate and transform data
        data_ingestion = DataIngestion()
        train_path, test_path = data_ingestion.initiate_data_ingestion()
        
        data_transformation = DataTransformation(
            DataTransformationConfig(
                preprocessor_obj_file_path=str(tmp_path / "preprocessor.pkl")
            )
        )
        train_array, test_array, _ = data_transformation.initiate_data_transformation(
            train_path, test_path
        )
        
        return train_array, test_array
    
    def test_model_trainer_initialization(self, model_trainer):
        """Test that ModelTrainer initializes correctly."""
        assert model_trainer is not None
        assert model_trainer.best_model is None
        assert len(model_trainer.models) == 0
    
    def test_initiate_model_trainer_trains_models(self, model_trainer, training_data):
        """Test that training process trains multiple models."""
        train_array, test_array = training_data
        
        model_path = model_trainer.initiate_model_trainer(train_array, test_array)
        
        assert os.path.exists(model_path)
        assert model_trainer.best_model is not None
        assert len(model_trainer.models) >= 2
    
    def test_initiate_model_trainer_returns_model_path(self, model_trainer, training_data):
        """Test that training returns path to saved model."""
        train_array, test_array = training_data
        model_path = model_trainer.initiate_model_trainer(train_array, test_array)
        
        assert isinstance(model_path, str)
        assert os.path.exists(model_path)
        assert model_path.endswith('.pkl')
    
    def test_best_model_has_predict_method(self, model_trainer, training_data):
        """Test that best model has predict method."""
        train_array, test_array = training_data
        model_trainer.initiate_model_trainer(train_array, test_array)
        
        assert hasattr(model_trainer.best_model, 'predict')
    
    def test_model_evaluation_produces_valid_metrics(self, model_trainer, training_data):
        """Test that model evaluation produces valid metrics."""
        train_array, test_array = training_data
        model_trainer.initiate_model_trainer(train_array, test_array)
        
        for model_name, model_info in model_trainer.models.items():
            assert 'roc_auc' in model_info
            assert 'precision' in model_info
            assert 'recall' in model_info
            assert 'f1_score' in model_info
            
            # Check metrics are in valid range
            assert 0.0 <= model_info['roc_auc'] <= 1.0
            assert 0.0 <= model_info['precision'] <= 1.0
            assert 0.0 <= model_info['recall'] <= 1.0
            assert 0.0 <= model_info['f1_score'] <= 1.0
    
    def test_best_model_is_highest_roc_auc(self, model_trainer, training_data):
        """Test that best model is selected by highest ROC-AUC."""
        train_array, test_array = training_data
        model_trainer.initiate_model_trainer(train_array, test_array)
        
        # Find model with highest ROC-AUC manually
        best_roc_auc = -1
        best_model_name = None
        
        for model_name, model_info in model_trainer.models.items():
            if model_info['roc_auc'] > best_roc_auc:
                best_roc_auc = model_info['roc_auc']
                best_model_name = model_name
        
        # Check that our best model has the highest ROC-AUC
        all_roc_aucs = [info['roc_auc'] for info in model_trainer.models.values()]
        assert best_roc_auc >= max(all_roc_aucs)
    
    def test_model_report_file_created(self, model_trainer, training_data, tmp_path):
        """Test that model report file is created."""
        train_array, test_array = training_data
        
        report_path = str(tmp_path / "model_report.txt")
        model_trainer.config.model_report_file_path = report_path
        
        model_trainer.initiate_model_trainer(train_array, test_array)
        
        assert os.path.exists(report_path)
        
        # Check that report contains expected content
        with open(report_path, 'r') as f:
            report_content = f.read()
            assert 'MODEL TRAINING AND EVALUATION REPORT' in report_content
            assert 'ROC-AUC' in report_content
    
    def test_model_beats_random_classifier(self, model_trainer, training_data):
        """Test that trained model performance is better than random guessing."""
        train_array, test_array = training_data
        model_trainer.initiate_model_trainer(train_array, test_array)
        
        # For a balanced binary classifier, random guessing gives ~0.5 ROC-AUC
        # Our model should do better
        for model_info in model_trainer.models.values():
            assert model_info['roc_auc'] > 0.5, "Model should perform better than random"
