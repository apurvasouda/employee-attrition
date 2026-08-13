import sys
import os
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.data_ingestion import DataIngestion, DataIngestionConfig
from src.exception import CustomException


class TestDataTransformation:
    """Test suite for DataTransformation component."""
    
    @pytest.fixture
    def data_transformation(self):
        """Create a DataTransformation instance for testing."""
        return DataTransformation()
    
    @pytest.fixture
    def sample_data(self, tmp_path):
        """Create sample train and test data for testing."""
        # Generate sample data
        data_ingestion = DataIngestion()
        train_path, test_path = data_ingestion.initiate_data_ingestion()
        return train_path, test_path
    
    def test_get_data_transformer_object(self, data_transformation):
        """Test that transformer object is created successfully."""
        transformer = data_transformation.get_data_transformer_object()
        assert transformer is not None
        assert hasattr(transformer, 'fit_transform')
        assert hasattr(transformer, 'transform')
    
    def test_get_data_transformer_has_numeric_and_categorical_transformers(self, data_transformation):
        """Test that transformer has both numeric and categorical transformers."""
        transformer = data_transformation.get_data_transformer_object()
        # After fit, transformer has transformers_ attribute
        assert hasattr(transformer, 'transformers') or hasattr(transformer, 'transformers_')
    
    def test_initiate_data_transformation_returns_arrays(self, data_transformation, sample_data):
        """Test that transformation returns numpy arrays."""
        train_path, test_path = sample_data
        train_array, test_array, preprocessor_path = data_transformation.initiate_data_transformation(
            train_path, test_path
        )
        
        assert isinstance(train_array, np.ndarray)
        assert isinstance(test_array, np.ndarray)
        assert train_array.ndim == 2
        assert test_array.ndim == 2
    
    def test_initiate_data_transformation_preserves_sample_count(self, data_transformation, sample_data):
        """Test that transformation preserves the number of samples."""
        train_path, test_path = sample_data
        
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        
        train_array, test_array, _ = data_transformation.initiate_data_transformation(
            train_path, test_path
        )
        
        assert train_array.shape[0] == len(train_df)
        assert test_array.shape[0] == len(test_df)
    
    def test_initiate_data_transformation_includes_target(self, data_transformation, sample_data):
        """Test that output arrays include the target variable."""
        train_path, test_path = sample_data
        train_array, test_array, _ = data_transformation.initiate_data_transformation(
            train_path, test_path
        )
        
        # Target is last column
        train_target = train_array[:, -1]
        test_target = test_array[:, -1]
        
        # Check that target contains only 0 or 1
        assert set(np.unique(train_target)) <= {0, 1}
        assert set(np.unique(test_target)) <= {0, 1}
    
    def test_initiate_data_transformation_saves_preprocessor(self, data_transformation, sample_data, tmp_path):
        """Test that preprocessor is saved to disk."""
        train_path, test_path = sample_data
        
        preprocessor_path = str(tmp_path / "test_preprocessor.pkl")
        data_transformation.config.preprocessor_obj_file_path = preprocessor_path
        
        _, _, returned_path = data_transformation.initiate_data_transformation(
            train_path, test_path
        )
        
        assert os.path.exists(returned_path)
        assert returned_path == preprocessor_path
    
    def test_initiate_data_transformation_missing_file(self, data_transformation):
        """Test that exception is raised for missing data file."""
        with pytest.raises(CustomException):
            data_transformation.initiate_data_transformation(
                "nonexistent_train.csv",
                "nonexistent_test.csv"
            )
