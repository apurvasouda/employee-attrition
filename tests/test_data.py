import sys
import os
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.components.data_ingestion import DataIngestion, DataIngestionConfig
from src.exception import CustomException


class TestDataIngestion:
    """Test suite for DataIngestion component."""
    
    @pytest.fixture
    def data_ingestion(self):
        """Create a DataIngestion instance for testing."""
        config = DataIngestionConfig()
        return DataIngestion(config)
    
    def test_load_raw_data_success(self, data_ingestion):
        """Test successful loading of raw CSV data."""
        df = data_ingestion.load_raw_data()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert 'Attrition' in df.columns
    
    def test_load_raw_data_file_not_found(self, data_ingestion):
        """Test that CustomException is raised for missing file."""
        data_ingestion.config.raw_data_path = "nonexistent.csv"
        with pytest.raises(CustomException):
            data_ingestion.load_raw_data()
    
    def test_validate_schema_success(self, data_ingestion):
        """Test successful schema validation."""
        df = data_ingestion.load_raw_data()
        result = data_ingestion.validate_schema(df)
        assert result is True
    
    def test_validate_schema_missing_columns(self, data_ingestion):
        """Test schema validation with missing columns."""
        df = data_ingestion.load_raw_data()
        df_missing = df.drop(columns=['Attrition'])
        with pytest.raises(CustomException):
            data_ingestion.validate_schema(df_missing)
    
    def test_check_data_quality(self, data_ingestion):
        """Test data quality check returns expected metrics."""
        df = data_ingestion.load_raw_data()
        quality_report = data_ingestion.check_data_quality(df)
        
        assert 'total_rows' in quality_report
        assert 'total_columns' in quality_report
        assert 'missing_values' in quality_report
        assert 'duplicate_rows' in quality_report
        assert 'memory_usage_mb' in quality_report
        
        assert quality_report['total_rows'] == len(df)
        assert quality_report['total_columns'] == len(df.columns)
    
    def test_remove_non_informative_columns(self, data_ingestion):
        """Test removal of non-informative columns."""
        df = data_ingestion.load_raw_data()
        original_shape = df.shape
        df_cleaned = data_ingestion.remove_non_informative_columns(df)
        
        # Check that non-informative columns are removed
        assert 'EmployeeNumber' not in df_cleaned.columns or 'EmployeeNumber' not in df.columns
        assert df_cleaned.shape[0] == original_shape[0]  # Same number of rows
        assert df_cleaned.shape[1] <= original_shape[1]  # Fewer or same columns
    
    def test_initiate_data_ingestion_creates_output_files(self, data_ingestion, tmp_path):
        """Test that data ingestion creates train and test CSV files."""
        # Update paths to use temp directory
        data_ingestion.config.train_data_path = str(tmp_path / "train.csv")
        data_ingestion.config.test_data_path = str(tmp_path / "test.csv")
        
        train_path, test_path = data_ingestion.initiate_data_ingestion()
        
        assert os.path.exists(train_path)
        assert os.path.exists(test_path)
        
        # Verify data integrity
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        
        assert len(train_df) > 0
        assert len(test_df) > 0
        assert 'Attrition' in train_df.columns
        assert 'Attrition' in test_df.columns
    
    def test_initiate_data_ingestion_train_test_split_ratio(self, data_ingestion, tmp_path):
        """Test that train/test split is approximately 80/20."""
        data_ingestion.config.train_data_path = str(tmp_path / "train.csv")
        data_ingestion.config.test_data_path = str(tmp_path / "test.csv")
        
        train_path, test_path = data_ingestion.initiate_data_ingestion()
        
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        
        total = len(train_df) + len(test_df)
        train_ratio = len(train_df) / total
        
        # Allow for some tolerance
        assert 0.75 < train_ratio < 0.85
