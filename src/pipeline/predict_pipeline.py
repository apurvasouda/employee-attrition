import os
import sys
import pandas as pd
import numpy as np
from dataclasses import dataclass

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object, validate_input_data


@dataclass
class PredictionPipelineConfig:
    """Configuration for the prediction pipeline."""
    model_path: str = os.path.join("artifacts", "model.pkl")
    preprocessor_path: str = os.path.join("artifacts", "preprocessor.pkl")


class PredictionPipeline:
    """
    Orchestrates the prediction pipeline for new employee data.
    
    Loads a trained model and preprocessor, then makes predictions
    on new employee records.
    """
    
    def __init__(self, config: PredictionPipelineConfig = None):
        """
        Initialize PredictionPipeline with configuration.
        
        Args:
            config: PredictionPipelineConfig object
        """
        self.config = config or PredictionPipelineConfig()
        self.model = None
        self.preprocessor = None
        
    def load_artifacts(self) -> None:
        """
        Load the trained model and preprocessor from disk.
        
        Raises:
            CustomException: If artifacts cannot be loaded
        """
        try:
            logging.info("Loading artifacts for prediction...")
            
            # Load model
            if not os.path.exists(self.config.model_path):
                raise FileNotFoundError(f"Model not found at {self.config.model_path}")
            
            self.model = load_object(self.config.model_path)
            logging.info(f"Model loaded from {self.config.model_path}")
            
            # Load preprocessor
            if not os.path.exists(self.config.preprocessor_path):
                raise FileNotFoundError(f"Preprocessor not found at {self.config.preprocessor_path}")
            
            self.preprocessor = load_object(self.config.preprocessor_path)
            logging.info(f"Preprocessor loaded from {self.config.preprocessor_path}")
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def validate_input(self, input_data: pd.DataFrame) -> bool:
        """
        Validate input data before prediction.
        
        Args:
            input_data: DataFrame with employee features
            
        Returns:
            bool: True if input is valid
            
        Raises:
            CustomException: If validation fails
        """
        try:
            validate_input_data(input_data)
            
            # Check required columns
            required_columns = {
                'Age', 'BusinessTravel', 'DailyRate', 'Department',
                'DistanceFromHome', 'Education', 'EducationField',
                'EnvironmentSatisfaction', 'Gender', 'HourlyRate',
                'JobInvolvement', 'JobLevel', 'JobRole', 'JobSatisfaction',
                'MaritalStatus', 'MonthlyIncome', 'MonthlyRate', 'NumCompaniesWorked',
                'OverTime', 'PercentSalaryHike', 'PerformanceRating',
                'RelationshipSatisfaction', 'StockOptionLevel', 'TotalWorkingYears',
                'TrainingTimesLastYear', 'WorkLifeBalance', 'YearsAtCompany',
                'YearsInCurrentRole', 'YearsSinceLastPromotion', 'YearsWithCurrManager'
            }
            
            missing_cols = required_columns - set(input_data.columns)
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            logging.info("Input validation successful")
            return True
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def predict(self, input_data: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions on new employee data.
        
        Args:
            input_data: DataFrame with employee features
            
        Returns:
            pd.DataFrame: Original data with predictions and probabilities
            
        Raises:
            CustomException: If prediction fails
        """
        try:
            logging.info(f"Making predictions for {len(input_data)} records")
            
            # Validate input
            self.validate_input(input_data)
            
            # Preprocess features
            input_features_scaled = self.preprocessor.transform(input_data)
            logging.info(f"Features preprocessed. Shape: {input_features_scaled.shape}")
            
            # Make predictions
            predictions = self.model.predict(input_features_scaled)
            
            # Get prediction probabilities
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(input_features_scaled)[:, 1]
            else:
                # For models without predict_proba, use decision_function
                probabilities = self.model.decision_function(input_features_scaled)
                # Scale to [0, 1]
                probabilities = 1 / (1 + np.exp(-probabilities))
            
            logging.info(f"Predictions completed. Attrition rate: {predictions.mean():.2%}")
            
            # Create results dataframe
            results = input_data.copy()
            results['attrition_prediction'] = predictions
            results['attrition_probability'] = probabilities
            results['attrition_label'] = results['attrition_prediction'].map({1: 'Yes', 0: 'No'})
            
            return results
            
        except Exception as e:
            raise CustomException(e, sys)
    
    def predict_single(self, employee_data: dict) -> dict:
        """
        Make a prediction for a single employee.
        
        Args:
            employee_data: Dictionary with employee features
            
        Returns:
            dict: Prediction result with probability
            
        Raises:
            CustomException: If prediction fails
        """
        try:
            logging.info("Making prediction for single employee")
            
            # Convert to DataFrame
            df = pd.DataFrame([employee_data])
            
            # Get predictions
            results = self.predict(df)
            
            # Extract single record
            prediction_result = {
                'attrition_prediction': int(results['attrition_prediction'].iloc[0]),
                'attrition_probability': float(results['attrition_probability'].iloc[0]),
                'attrition_label': results['attrition_label'].iloc[0]
            }
            
            logging.info(f"Single prediction result: {prediction_result}")
            return prediction_result
            
        except Exception as e:
            raise CustomException(e, sys)


class CustomData:
    """
    Class to handle custom input data for prediction.
    Allows users to create prediction data in a structured way.
    """
    
    def __init__(self, **kwargs):
        """
        Initialize with employee data.
        
        Args:
            **kwargs: Employee features as keyword arguments
        """
        self.data = kwargs
        
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert custom data to DataFrame.
        
        Returns:
            pd.DataFrame: Single row DataFrame with employee data
            
        Raises:
            CustomException: If conversion fails
        """
        try:
            df = pd.DataFrame([self.data])
            logging.info(f"Custom data converted to DataFrame")
            return df
            
        except Exception as e:
            raise CustomException(e, sys)


def predict_from_csv(csv_path: str, model_path: str = None, preprocessor_path: str = None) -> pd.DataFrame:
    """
    Make predictions from a CSV file.
    
    Args:
        csv_path: Path to CSV file with employee data
        model_path: Optional path to model (uses default if None)
        preprocessor_path: Optional path to preprocessor (uses default if None)
        
    Returns:
        pd.DataFrame: Predictions for all employees
        
    Raises:
        CustomException: If prediction fails
    """
    try:
        logging.info(f"Loading data from {csv_path}")
        
        # Load input data
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        
        input_data = pd.read_csv(csv_path)
        logging.info(f"Data loaded. Shape: {input_data.shape}")
        
        # Create config with custom paths if provided
        config = PredictionPipelineConfig()
        if model_path:
            config.model_path = model_path
        if preprocessor_path:
            config.preprocessor_path = preprocessor_path
        
        # Initialize pipeline and make predictions
        pipeline = PredictionPipeline(config)
        pipeline.load_artifacts()
        
        results = pipeline.predict(input_data)
        logging.info(f"Predictions completed for {len(results)} records")
        
        return results
        
    except Exception as e:
        raise CustomException(e, sys)


def main():
    """Main entry point for prediction pipeline."""
    try:
        logging.info("Starting Prediction Pipeline")
        
        # Example: Load artifacts and make predictions
        pipeline = PredictionPipeline()
        pipeline.load_artifacts()
        
        # Example: Predict from test data
        test_data_path = os.path.join("data", "test.csv")
        if os.path.exists(test_data_path):
            test_data = pd.read_csv(test_data_path)
            # Remove target column if it exists
            if 'Attrition' in test_data.columns:
                test_data = test_data.drop(columns=['Attrition'])
            
            results = pipeline.predict(test_data.head(10))
            
            print("\n" + "=" * 80)
            print("PREDICTION RESULTS (First 10 records)")
            print("=" * 80)
            print(results[['Age', 'Department', 'JobRole', 'attrition_prediction', 
                          'attrition_probability', 'attrition_label']].to_string())
            print("=" * 80)
        else:
            logging.warning(f"Test data not found at {test_data_path}")
        
    except Exception as e:
        logging.error(f"Prediction pipeline failed: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
