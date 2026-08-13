import sys
import os
import pytest
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline.predict_pipeline import (
    PredictionPipeline, PredictionPipelineConfig,
    CustomData, predict_from_csv
)
from src.pipeline.train_pipeline import TrainingPipeline
from src.exception import CustomException


class TestPredictionPipeline:
    """Test suite for PredictionPipeline."""
    
    @pytest.fixture
    def trained_pipeline(self, tmp_path):
        """Create a trained model using TrainingPipeline."""
        # Change to temp directory for artifacts
        original_dir = os.getcwd()
        
        # Train a model
        training_pipeline = TrainingPipeline()
        results = training_pipeline.run()
        
        return results
    
    def test_load_artifacts_success(self, trained_pipeline):
        """Test successful loading of model and preprocessor."""
        config = PredictionPipelineConfig(
            model_path=trained_pipeline['model_path'],
            preprocessor_path=trained_pipeline['preprocessor_path']
        )
        
        pipeline = PredictionPipeline(config)
        pipeline.load_artifacts()
        
        assert pipeline.model is not None
        assert pipeline.preprocessor is not None
    
    def test_load_artifacts_model_not_found(self):
        """Test exception when model file not found."""
        config = PredictionPipelineConfig(
            model_path="nonexistent_model.pkl",
            preprocessor_path="artifacts/preprocessor.pkl"
        )
        
        pipeline = PredictionPipeline(config)
        with pytest.raises(CustomException):
            pipeline.load_artifacts()
    
    def test_load_artifacts_preprocessor_not_found(self, trained_pipeline):
        """Test exception when preprocessor file not found."""
        config = PredictionPipelineConfig(
            model_path=trained_pipeline['model_path'],
            preprocessor_path="nonexistent_preprocessor.pkl"
        )
        
        pipeline = PredictionPipeline(config)
        with pytest.raises(CustomException):
            pipeline.load_artifacts()
    
    def test_validate_input_success(self, trained_pipeline):
        """Test successful input validation."""
        config = PredictionPipelineConfig(
            model_path=trained_pipeline['model_path'],
            preprocessor_path=trained_pipeline['preprocessor_path']
        )
        
        pipeline = PredictionPipeline(config)
        
        # Create valid input
        test_data = pd.read_csv(trained_pipeline['test_data_path'])
        test_input = test_data.drop(columns=['Attrition']).head(5)
        
        result = pipeline.validate_input(test_input)
        assert result is True
    
    def test_validate_input_missing_columns(self, trained_pipeline):
        """Test validation fails with missing columns."""
        config = PredictionPipelineConfig(
            model_path=trained_pipeline['model_path'],
            preprocessor_path=trained_pipeline['preprocessor_path']
        )
        
        pipeline = PredictionPipeline(config)
        
        # Create input with missing columns
        test_data = pd.read_csv(trained_pipeline['test_data_path'])
        invalid_input = test_data[['Age', 'Department']].head(5)
        
        with pytest.raises(CustomException):
            pipeline.validate_input(invalid_input)
    
    def test_predict_returns_dataframe(self, trained_pipeline):
        """Test that predict returns a DataFrame with predictions."""
        config = PredictionPipelineConfig(
            model_path=trained_pipeline['model_path'],
            preprocessor_path=trained_pipeline['preprocessor_path']
        )
        
        pipeline = PredictionPipeline(config)
        pipeline.load_artifacts()
        
        test_data = pd.read_csv(trained_pipeline['test_data_path'])
        test_input = test_data.drop(columns=['Attrition']).head(10)
        
        results = pipeline.predict(test_input)
        
        assert isinstance(results, pd.DataFrame)
        assert 'attrition_prediction' in results.columns
        assert 'attrition_probability' in results.columns
        assert 'attrition_label' in results.columns
        assert len(results) == 10
    
    def test_predict_probability_in_valid_range(self, trained_pipeline):
        """Test that prediction probabilities are between 0 and 1."""
        config = PredictionPipelineConfig(
            model_path=trained_pipeline['model_path'],
            preprocessor_path=trained_pipeline['preprocessor_path']
        )
        
        pipeline = PredictionPipeline(config)
        pipeline.load_artifacts()
        
        test_data = pd.read_csv(trained_pipeline['test_data_path'])
        test_input = test_data.drop(columns=['Attrition']).head(20)
        
        results = pipeline.predict(test_input)
        
        assert (results['attrition_probability'] >= 0).all()
        assert (results['attrition_probability'] <= 1).all()
    
    def test_predict_label_values(self, trained_pipeline):
        """Test that prediction labels are 'Yes' or 'No'."""
        config = PredictionPipelineConfig(
            model_path=trained_pipeline['model_path'],
            preprocessor_path=trained_pipeline['preprocessor_path']
        )
        
        pipeline = PredictionPipeline(config)
        pipeline.load_artifacts()
        
        test_data = pd.read_csv(trained_pipeline['test_data_path'])
        test_input = test_data.drop(columns=['Attrition']).head(20)
        
        results = pipeline.predict(test_input)
        
        assert set(results['attrition_label'].unique()).issubset({'Yes', 'No'})
    
    def test_predict_single(self, trained_pipeline):
        """Test single prediction."""
        config = PredictionPipelineConfig(
            model_path=trained_pipeline['model_path'],
            preprocessor_path=trained_pipeline['preprocessor_path']
        )
        
        pipeline = PredictionPipeline(config)
        pipeline.load_artifacts()
        
        test_data = pd.read_csv(trained_pipeline['test_data_path'])
        employee_data = test_data.drop(columns=['Attrition']).iloc[0].to_dict()
        
        result = pipeline.predict_single(employee_data)
        
        assert isinstance(result, dict)
        assert 'attrition_prediction' in result
        assert 'attrition_probability' in result
        assert 'attrition_label' in result
        assert result['attrition_label'] in ['Yes', 'No']


class TestCustomData:
    """Test suite for CustomData class."""
    
    def test_custom_data_to_dataframe(self):
        """Test conversion of CustomData to DataFrame."""
        data = CustomData(Age=35, Department='Sales', MonthlyIncome=5000)
        df = data.to_dataframe()
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert df.iloc[0]['Age'] == 35
        assert df.iloc[0]['Department'] == 'Sales'
        assert df.iloc[0]['MonthlyIncome'] == 5000


class TestPredictionUtilities:
    """Test suite for prediction utility functions."""
    
    def test_predict_from_csv(self, tmp_path):
        """Test prediction from CSV file."""
        # First, create a trained model
        from src.pipeline.train_pipeline import TrainingPipeline
        
        training_pipeline = TrainingPipeline()
        results = training_pipeline.run()
        
        # Use the test data CSV for prediction
        test_csv = results['test_data_path']
        
        predictions = predict_from_csv(
            test_csv,
            model_path=results['model_path'],
            preprocessor_path=results['preprocessor_path']
        )
        
        assert isinstance(predictions, pd.DataFrame)
        assert 'attrition_prediction' in predictions.columns
        assert 'attrition_probability' in predictions.columns
        assert 'attrition_label' in predictions.columns
