import os
import sys
import pandas as pd
import numpy as np
from dataclasses import dataclass
from pathlib import Path

from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:
    """Configuration for data ingestion."""
    train_data_path: str = os.path.join("data", "train.csv")
    test_data_path: str = os.path.join("data", "test.csv")
    raw_data_path: str = os.path.join("data", "WA_Fn-UseC_-HR-Employee-Attrition.csv")


class DataIngestion:
    """
    Handles loading, validation, and initial processing of employee attrition data.
    """
    
    def __init__(self, config: DataIngestionConfig = None):
        """
        Initialize DataIngestion with configuration.
        
        Args:
            config: DataIngestionConfig object with file paths
        """
        self.config = config or DataIngestionConfig()
        self.df = None
        
    def load_raw_data(self) -> pd.DataFrame:
        """
        Load raw CSV data from the specified path.
        
        Returns:
            pd.DataFrame: Loaded data
            
        Raises:
            CustomException: If file not found or data loading fails
        """
        try:
            logging.info(f"Loading raw data from {self.config.raw_data_path}")
            
            if not os.path.exists(self.config.raw_data_path):
                raise FileNotFoundError(f"Data file not found: {self.config.raw_data_path}")
            
            df = pd.read_csv(self.config.raw_data_path)
            logging.info(f"Data loaded successfully. Shape: {df.shape}")
            
            return df
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def validate_schema(self, df: pd.DataFrame) -> bool:
        """
        Validate that the data has the expected schema.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            bool: True if schema is valid
            
        Raises:
            CustomException: If validation fails
        """
        try:
            required_columns = {
                'Age', 'Attrition', 'BusinessTravel', 'DailyRate', 'Department',
                'DistanceFromHome', 'Education', 'EducationField', 'EmployeeCount',
                'EmployeeNumber', 'EnvironmentSatisfaction', 'Gender', 'HourlyRate',
                'JobInvolvement', 'JobLevel', 'JobRole', 'JobSatisfaction',
                'MaritalStatus', 'MonthlyIncome', 'MonthlyRate', 'NumCompaniesWorked',
                'Over18', 'OverTime', 'PercentSalaryHike', 'PerformanceRating',
                'RelationshipSatisfaction', 'StandardHours', 'StockOptionLevel',
                'TotalWorkingYears', 'TrainingTimesLastYear', 'WorkLifeBalance',
                'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion',
                'YearsWithCurrManager'
            }
            
            missing_cols = required_columns - set(df.columns)
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            logging.info("Schema validation passed")
            return True
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def check_data_quality(self, df: pd.DataFrame) -> dict:
        """
        Check data quality and return statistics.
        
        Args:
            df: DataFrame to check
            
        Returns:
            dict: Data quality statistics
        """
        try:
            quality_report = {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'missing_values': int(df.isna().sum().sum()),
                'duplicate_rows': int(df.duplicated().sum()),
                'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
            }
            
            logging.info(f"Data Quality Report: {quality_report}")
            return quality_report
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def remove_non_informative_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove columns that are constant or non-informative.
        
        Args:
            df: Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with non-informative columns removed
        """
        try:
            # Columns to drop as per README: EmployeeCount, EmployeeNumber, Over18, StandardHours
            cols_to_drop = []
            
            # Drop explicitly identified non-informative columns
            non_informative = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
            cols_to_drop.extend([col for col in non_informative if col in df.columns])
            
            # Drop columns with only one unique value
            for col in df.columns:
                if df[col].nunique() == 1:
                    cols_to_drop.append(col)
            
            if cols_to_drop:
                logging.info(f"Dropping non-informative columns: {cols_to_drop}")
                df = df.drop(columns=cols_to_drop)
            
            return df
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def initiate_data_ingestion(self) -> tuple:
        """
        Main method to orchestrate the data ingestion process.
        
        Returns:
            tuple: (raw_data_path, train_data_path, test_data_path)
            
        Raises:
            CustomException: If any step fails
        """
        try:
            logging.info("Starting data ingestion")
            
            # Load raw data
            df = self.load_raw_data()
            
            # Validate schema
            self.validate_schema(df)
            
            # Check data quality
            self.check_data_quality(df)
            
            # Remove non-informative columns
            df = self.remove_non_informative_columns(df)
            
            logging.info(f"Data ingestion completed. Final shape: {df.shape}")
            
            # Create data directory if it doesn't exist
            os.makedirs(os.path.dirname(self.config.train_data_path), exist_ok=True)
            
            # Split into train and test (80/20 split)
            train_df = df.sample(frac=0.8, random_state=42)
            test_df = df.drop(train_df.index)
            
            logging.info(f"Train set shape: {train_df.shape}")
            logging.info(f"Test set shape: {test_df.shape}")
            
            # Save processed data
            train_df.to_csv(self.config.train_data_path, index=False)
            test_df.to_csv(self.config.test_data_path, index=False)
            
            logging.info(f"Train data saved to {self.config.train_data_path}")
            logging.info(f"Test data saved to {self.config.test_data_path}")
            
            return (
                self.config.train_data_path,
                self.config.test_data_path
            )
            
        except Exception as e:
            raise CustomException(e, sys)
