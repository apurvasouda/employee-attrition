import os
import sys
import pandas as pd
import numpy as np
import joblib
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.exception import CustomException
from src.logger import logging


@dataclass
class DataTransformationConfig:
    """Configuration for data transformation."""
    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")


class DataTransformation:
    """
    Handles feature engineering, scaling, and encoding of the attrition dataset.
    """
    
    def __init__(self, config: DataTransformationConfig = None):
        """
        Initialize DataTransformation with configuration.
        
        Args:
            config: DataTransformationConfig object
        """
        self.config = config or DataTransformationConfig()
        self.preprocessor = None
        
    def get_data_transformer_object(self) -> ColumnTransformer:
        """
        Create and return a ColumnTransformer with preprocessing pipelines.
        
        Returns:
            ColumnTransformer: Preprocessor with scaling and encoding
            
        Raises:
            CustomException: If transformer creation fails
        """
        try:
            logging.info("Creating data transformation pipelines")
            
            # Numeric features to scale
            numeric_features = [
                'Age', 'DailyRate', 'DistanceFromHome', 'Education',
                'EnvironmentSatisfaction', 'HourlyRate', 'JobInvolvement',
                'JobLevel', 'JobSatisfaction', 'MonthlyIncome', 'MonthlyRate',
                'NumCompaniesWorked', 'PercentSalaryHike', 'PerformanceRating',
                'RelationshipSatisfaction', 'StockOptionLevel',
                'TotalWorkingYears', 'TrainingTimesLastYear', 'WorkLifeBalance',
                'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion',
                'YearsWithCurrManager'
            ]
            
            # Categorical features to encode
            categorical_features = [
                'BusinessTravel', 'Department', 'EducationField', 'Gender',
                'JobRole', 'MaritalStatus', 'OverTime'
            ]
            
            # Numeric pipeline: StandardScaler
            numeric_transformer = Pipeline(
                steps=[('scaler', StandardScaler())]
            )
            
            # Categorical pipeline: OneHotEncoder
            categorical_transformer = Pipeline(
                steps=[
                    ('onehot', OneHotEncoder(
                        drop='first',  # Drop first category to avoid multicollinearity
                        sparse_output=False,
                        handle_unknown='ignore'
                    ))
                ]
            )
            
            # Combine transformers
            preprocessor = ColumnTransformer(
                transformers=[
                    ('num', numeric_transformer, numeric_features),
                    ('cat', categorical_transformer, categorical_features)
                ]
            )
            
            logging.info("Data transformation pipelines created successfully")
            return preprocessor
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def get_feature_names(self, preprocessor: ColumnTransformer, 
                         numeric_features: list, categorical_features: list) -> list:
        """
        Get feature names after transformation.
        
        Args:
            preprocessor: Fitted ColumnTransformer
            numeric_features: List of numeric feature names
            categorical_features: List of categorical feature names
            
        Returns:
            list: All feature names after transformation
        """
        try:
            feature_names = numeric_features.copy()
            
            # Get one-hot encoded categorical feature names
            if hasattr(preprocessor.named_transformers_['cat']['onehot'], 'get_feature_names_out'):
                cat_features = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(
                    categorical_features
                )
                feature_names.extend(cat_features)
            
            return feature_names
            
        except Exception as e:
            logging.warning(f"Could not retrieve feature names: {str(e)}")
            return []
    
    def initiate_data_transformation(self, train_path: str, test_path: str) -> tuple:
        """
        Main method to orchestrate the data transformation process.
        
        Args:
            train_path: Path to training data
            test_path: Path to test data
            
        Returns:
            tuple: (train_array, test_array, preprocessor_path)
            
        Raises:
            CustomException: If transformation fails
        """
        try:
            logging.info("Starting data transformation")
            
            # Load train and test data
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            
            logging.info(f"Train data loaded. Shape: {train_df.shape}")
            logging.info(f"Test data loaded. Shape: {test_df.shape}")
            
            # Separate features and target
            if 'Attrition' not in train_df.columns:
                raise ValueError("Target column 'Attrition' not found in data")
            
            # Convert target to binary
            train_df['Attrition'] = train_df['Attrition'].map({'Yes': 1, 'No': 0})
            test_df['Attrition'] = test_df['Attrition'].map({'Yes': 1, 'No': 0})
            
            # Separate features and target
            train_features = train_df.drop(columns=['Attrition'])
            train_target = train_df['Attrition']
            
            test_features = test_df.drop(columns=['Attrition'])
            test_target = test_df['Attrition']
            
            logging.info(f"Features shape - Train: {train_features.shape}, Test: {test_features.shape}")
            logging.info(f"Target shape - Train: {train_target.shape}, Test: {test_target.shape}")
            
            # Create preprocessor
            preprocessor = self.get_data_transformer_object()
            
            # Fit preprocessor on training data and transform both train and test
            logging.info("Fitting preprocessor on training data")
            train_features_transformed = preprocessor.fit_transform(train_features)
            
            logging.info("Transforming test data")
            test_features_transformed = preprocessor.transform(test_features)
            
            # Combine features and target into arrays
            train_array = np.c_[train_features_transformed, np.array(train_target)]
            test_array = np.c_[test_features_transformed, np.array(test_target)]
            
            logging.info(f"Transformed train array shape: {train_array.shape}")
            logging.info(f"Transformed test array shape: {test_array.shape}")
            
            # Save preprocessor
            os.makedirs(os.path.dirname(self.config.preprocessor_obj_file_path), exist_ok=True)
            joblib.dump(preprocessor, self.config.preprocessor_obj_file_path)
            
            logging.info(f"Preprocessor saved to {self.config.preprocessor_obj_file_path}")
            
            return (
                train_array,
                test_array,
                self.config.preprocessor_obj_file_path
            )
            
        except Exception as e:
            raise CustomException(e, sys)
