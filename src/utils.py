import os
import sys
import joblib
import pickle
from pathlib import Path

from src.exception import CustomException
from src.logger import logging


def save_object(file_path: str, obj: object) -> None:
    """
    Save a Python object to a pickle file.
    
    Args:
        file_path: Path where the object should be saved
        obj: Object to save
        
    Raises:
        CustomException: If saving fails
    """
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        
        with open(file_path, 'wb') as file_obj:
            joblib.dump(obj, file_obj)
        
        logging.info(f"Object saved successfully at {file_path}")
        
    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path: str) -> object:
    """
    Load a Python object from a pickle file.
    
    Args:
        file_path: Path to the pickle file
        
    Returns:
        object: The loaded object
        
    Raises:
        CustomException: If loading fails or file not found
    """
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        with open(file_path, 'rb') as file_obj:
            obj = joblib.load(file_obj)
        
        logging.info(f"Object loaded successfully from {file_path}")
        return obj
        
    except Exception as e:
        raise CustomException(e, sys)


def create_output_directory(dir_path: str) -> str:
    """
    Create output directory if it doesn't exist.
    
    Args:
        dir_path: Path to create
        
    Returns:
        str: The directory path
        
    Raises:
        CustomException: If directory creation fails
    """
    try:
        os.makedirs(dir_path, exist_ok=True)
        logging.info(f"Output directory created at {dir_path}")
        return dir_path
        
    except Exception as e:
        raise CustomException(e, sys)


def get_file_size(file_path: str) -> str:
    """
    Get the human-readable size of a file.
    
    Args:
        file_path: Path to the file
        
    Returns:
        str: File size in human-readable format
        
    Raises:
        CustomException: If file not found or cannot access file
    """
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        size_bytes = os.path.getsize(file_path)
        
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.2f} {unit}"
            size_bytes /= 1024.0
        
        return f"{size_bytes:.2f} TB"
        
    except Exception as e:
        raise CustomException(e, sys)


def validate_input_data(df: object) -> bool:
    """
    Validate that input data is a pandas DataFrame.
    
    Args:
        df: Object to validate
        
    Returns:
        bool: True if valid
        
    Raises:
        CustomException: If validation fails
    """
    try:
        import pandas as pd
        
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected DataFrame, got {type(df)}")
        
        if df.empty:
            raise ValueError("DataFrame is empty")
        
        logging.info("Input data validation passed")
        return True
        
    except Exception as e:
        raise CustomException(e, sys)
