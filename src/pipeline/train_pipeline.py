import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from src.exception import CustomException
from src.logger import logging
from src.utils import create_output_directory, get_file_size
from src.components.data_ingestion import DataIngestion, DataIngestionConfig
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.model_trainer import ModelTrainer, ModelTrainerConfig


@dataclass
class TrainingPipelineConfig:
    """Configuration for the training pipeline."""
    data_ingestion_config: DataIngestionConfig = field(default_factory=DataIngestionConfig)
    data_transformation_config: DataTransformationConfig = field(default_factory=DataTransformationConfig)
    model_trainer_config: ModelTrainerConfig = field(default_factory=ModelTrainerConfig)
    pipeline_output_dir: str = os.path.join("artifacts")


class TrainingPipeline:
    """
    Orchestrates the complete machine learning training pipeline.
    
    The pipeline consists of three stages:
    1. Data Ingestion: Load, validate, and split data
    2. Data Transformation: Preprocess features and encode categorical variables
    3. Model Training: Train multiple models and select the best one
    """
    
    def __init__(self, config: TrainingPipelineConfig = None):
        """
        Initialize TrainingPipeline with configuration.
        
        Args:
            config: TrainingPipelineConfig object
        """
        self.config = config or TrainingPipelineConfig()
        self.data_ingestion = None
        self.data_transformation = None
        self.model_trainer = None
        
    def run(self) -> dict:
        """
        Execute the complete training pipeline.
        
        Returns:
            dict: Pipeline results including paths to outputs
            
        Raises:
            CustomException: If any pipeline stage fails
        """
        try:
            logging.info("=" * 80)
            logging.info("STARTING TRAINING PIPELINE")
            logging.info("=" * 80)
            
            # Create output directory
            create_output_directory(self.config.pipeline_output_dir)
            
            # ============================================================
            # STAGE 1: DATA INGESTION
            # ============================================================
            logging.info("\n[STAGE 1] Initiating Data Ingestion...")
            logging.info("-" * 80)
            
            self.data_ingestion = DataIngestion(self.config.data_ingestion_config)
            train_data_path, test_data_path = self.data_ingestion.initiate_data_ingestion()
            
            logging.info(f"Data Ingestion completed successfully")
            logging.info(f"Training data: {train_data_path} ({get_file_size(train_data_path)})")
            logging.info(f"Test data: {test_data_path} ({get_file_size(test_data_path)})")
            
            # ============================================================
            # STAGE 2: DATA TRANSFORMATION
            # ============================================================
            logging.info("\n[STAGE 2] Initiating Data Transformation...")
            logging.info("-" * 80)
            
            self.data_transformation = DataTransformation(self.config.data_transformation_config)
            train_array, test_array, preprocessor_path = self.data_transformation.initiate_data_transformation(
                train_data_path, test_data_path
            )
            
            logging.info(f"Data Transformation completed successfully")
            logging.info(f"Preprocessor saved: {preprocessor_path} ({get_file_size(preprocessor_path)})")
            
            # ============================================================
            # STAGE 3: MODEL TRAINING
            # ============================================================
            logging.info("\n[STAGE 3] Initiating Model Training...")
            logging.info("-" * 80)
            
            self.model_trainer = ModelTrainer(self.config.model_trainer_config)
            model_path = self.model_trainer.initiate_model_trainer(train_array, test_array)
            
            logging.info(f"Model Training completed successfully")
            logging.info(f"Best model saved: {model_path} ({get_file_size(model_path)})")
            logging.info(f"Model report: {self.config.model_trainer_config.model_report_file_path}")
            
            # ============================================================
            # PIPELINE SUMMARY
            # ============================================================
            logging.info("\n" + "=" * 80)
            logging.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
            logging.info("=" * 80)
            
            pipeline_results = {
                'status': 'success',
                'train_data_path': train_data_path,
                'test_data_path': test_data_path,
                'preprocessor_path': preprocessor_path,
                'model_path': model_path,
                'model_report_path': self.config.model_trainer_config.model_report_file_path
            }
            
            logging.info(f"Pipeline Results: {pipeline_results}")
            
            return pipeline_results
            
        except Exception as e:
            logging.error(f"Training pipeline failed: {str(e)}")
            raise CustomException(e, sys)


def main():
    """Main entry point for the training pipeline."""
    try:
        pipeline = TrainingPipeline()
        results = pipeline.run()
        print("\n" + "=" * 80)
        print("PIPELINE EXECUTION SUMMARY")
        print("=" * 80)
        for key, value in results.items():
            print(f"{key}: {value}")
        print("=" * 80)
        
    except Exception as e:
        logging.error(f"Pipeline execution failed: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
