"""
FastAPI application for Employee Attrition Prediction.

Provides REST API endpoints for:
- Training the ML model
- Making predictions on new employee data
- Getting model information and status
"""

from fastapi import FastAPI, HTTPException, File, UploadFile, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
import os
import sys
import json
from datetime import datetime
import pandas as pd
import io

from src.exception import CustomException
from src.logger import logging
from src.pipeline.train_pipeline import TrainingPipeline, TrainingPipelineConfig
from src.pipeline.predict_pipeline import PredictionPipeline, PredictionPipelineConfig
from src.utils import load_object, get_file_size


# ============================================================
# Pydantic Models for Request/Response
# ============================================================

class EmployeeData(BaseModel):
    """Schema for a single employee prediction request."""
    Age: int = Field(..., ge=18, le=80, description="Employee age")
    BusinessTravel: str = Field(..., description="Business travel frequency")
    DailyRate: int = Field(..., ge=0, description="Daily rate")
    Department: str = Field(..., description="Department")
    DistanceFromHome: int = Field(..., ge=0, description="Distance from home in km")
    Education: int = Field(..., ge=1, le=5, description="Education level")
    EducationField: str = Field(..., description="Education field")
    EnvironmentSatisfaction: int = Field(..., ge=1, le=4, description="Environment satisfaction")
    Gender: str = Field(..., description="Gender")
    HourlyRate: int = Field(..., ge=0, description="Hourly rate")
    JobInvolvement: int = Field(..., ge=1, le=4, description="Job involvement")
    JobLevel: int = Field(..., ge=1, le=5, description="Job level")
    JobRole: str = Field(..., description="Job role")
    JobSatisfaction: int = Field(..., ge=1, le=4, description="Job satisfaction")
    MaritalStatus: str = Field(..., description="Marital status")
    MonthlyIncome: int = Field(..., ge=0, description="Monthly income")
    MonthlyRate: int = Field(..., ge=0, description="Monthly rate")
    NumCompaniesWorked: int = Field(..., ge=0, description="Number of companies worked")
    OverTime: str = Field(..., description="Overtime status")
    PercentSalaryHike: int = Field(..., ge=0, le=100, description="Percent salary hike")
    PerformanceRating: int = Field(..., ge=1, le=4, description="Performance rating")
    RelationshipSatisfaction: int = Field(..., ge=1, le=4, description="Relationship satisfaction")
    StockOptionLevel: int = Field(..., ge=0, le=4, description="Stock option level")
    TotalWorkingYears: int = Field(..., ge=0, description="Total working years")
    TrainingTimesLastYear: int = Field(..., ge=0, description="Training times last year")
    WorkLifeBalance: int = Field(..., ge=1, le=4, description="Work-life balance")
    YearsAtCompany: int = Field(..., ge=0, description="Years at company")
    YearsInCurrentRole: int = Field(..., ge=0, description="Years in current role")
    YearsSinceLastPromotion: int = Field(..., ge=0, description="Years since last promotion")
    YearsWithCurrManager: int = Field(..., ge=0, description="Years with current manager")


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    attrition_prediction: int = Field(..., description="0 = No, 1 = Yes")
    attrition_label: str = Field(..., description="Attrition label: 'Yes' or 'No'")
    attrition_probability: float = Field(..., ge=0, le=1, description="Probability of attrition")


class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions."""
    employees: List[EmployeeData] = Field(..., description="List of employees for prediction")


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[Dict[str, Any]] = Field(..., description="List of predictions")
    timestamp: str = Field(..., description="Prediction timestamp")
    total_records: int = Field(..., description="Total records processed")
    attrition_rate: float = Field(..., description="Overall attrition rate in predictions")


class TrainingStatus(BaseModel):
    """Response model for training status."""
    status: str = Field(..., description="Training status")
    message: str = Field(..., description="Status message")
    timestamp: str = Field(..., description="Timestamp")
    artifacts: Optional[Dict[str, str]] = Field(None, description="Artifact paths")


class ModelInfo(BaseModel):
    """Response model for model information."""
    model_exists: bool = Field(..., description="Whether model exists")
    model_path: str = Field(..., description="Path to model")
    model_size: Optional[str] = Field(None, description="Model file size")
    preprocessor_exists: bool = Field(..., description="Whether preprocessor exists")
    preprocessor_path: str = Field(..., description="Path to preprocessor")
    preprocessor_size: Optional[str] = Field(None, description="Preprocessor file size")
    last_trained: Optional[str] = Field(None, description="Last training timestamp")


# ============================================================
# Initialize FastAPI Application
# ============================================================

app = FastAPI(
    title="Employee Attrition Prediction API",
    description="REST API for training and making predictions on employee attrition",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware to allow cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for tracking training status
training_in_progress = False
last_training_time = None


# ============================================================
# Helper Functions
# ============================================================

def get_model_info() -> Dict[str, Any]:
    """Get information about the trained model."""
    model_config = PredictionPipelineConfig()
    
    model_exists = os.path.exists(model_config.model_path)
    preprocessor_exists = os.path.exists(model_config.preprocessor_path)
    
    info = {
        'model_exists': model_exists,
        'model_path': model_config.model_path,
        'preprocessor_exists': preprocessor_exists,
        'preprocessor_path': model_config.preprocessor_path
    }
    
    if model_exists:
        try:
            info['model_size'] = get_file_size(model_config.model_path)
        except:
            pass
    
    if preprocessor_exists:
        try:
            info['preprocessor_size'] = get_file_size(model_config.preprocessor_path)
        except:
            pass
    
    return info


# ============================================================
# API Endpoints
# ============================================================

@app.get("/", tags=["Health"])
async def root():
    """Root endpoint - API status check."""
    return {
        "message": "Employee Attrition Prediction API",
        "version": "1.0.0",
        "status": "running",
        "docs_url": "/docs"
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    model_info = get_model_info()
    
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_available": model_info['model_exists'] and model_info['preprocessor_exists']
    }


@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
async def get_model_information():
    """Get information about the trained model."""
    try:
        logging.info("Getting model information")
        info = get_model_info()
        
        return ModelInfo(**info)
        
    except Exception as e:
        logging.error(f"Failed to get model info: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train", response_model=TrainingStatus, tags=["Training"])
async def train_model(background_tasks: BackgroundTasks):
    """
    Train the ML model on the employee attrition dataset.
    
    This endpoint initiates the training pipeline which:
    1. Loads and validates data
    2. Transforms features (scaling, encoding)
    3. Trains multiple models and selects the best one
    
    Note: Training is performed in the background.
    """
    global training_in_progress, last_training_time
    
    try:
        if training_in_progress:
            raise HTTPException(
                status_code=409,
                detail="Training already in progress. Please wait for it to complete."
            )
        
        logging.info("Starting model training via API")
        training_in_progress = True
        
        def run_training():
            global training_in_progress, last_training_time
            try:
                pipeline = TrainingPipeline()
                results = pipeline.run()
                last_training_time = datetime.now().isoformat()
                logging.info("Training completed successfully")
            except Exception as e:
                logging.error(f"Training failed: {str(e)}")
            finally:
                training_in_progress = False
        
        # Run training in background
        background_tasks.add_task(run_training)
        
        return TrainingStatus(
            status="started",
            message="Model training started. Check status periodically.",
            timestamp=datetime.now().isoformat(),
            artifacts=None
        )
        
    except Exception as e:
        training_in_progress = False
        logging.error(f"Failed to start training: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/train/status", tags=["Training"])
async def training_status():
    """Get the status of the current or last training."""
    global training_in_progress, last_training_time
    
    model_info = get_model_info()
    
    return {
        "training_in_progress": training_in_progress,
        "last_trained": last_training_time,
        "model_available": model_info['model_exists'] and model_info['preprocessor_exists']
    }


@app.post("/predict/single", response_model=PredictionResponse, tags=["Prediction"])
async def predict_single(employee: EmployeeData):
    """
    Make a prediction for a single employee.
    
    Returns attrition prediction (0=No, 1=Yes) and probability.
    """
    try:
        logging.info("Processing single employee prediction")
        
        # Check if model exists
        model_config = PredictionPipelineConfig()
        if not os.path.exists(model_config.model_path):
            raise HTTPException(
                status_code=400,
                detail="Model not found. Please train the model first using /train endpoint."
            )
        
        # Load prediction pipeline
        pipeline = PredictionPipeline(model_config)
        pipeline.load_artifacts()
        
        # Convert employee data to dictionary
        employee_dict = employee.dict()
        
        # Make prediction
        result = pipeline.predict_single(employee_dict)
        
        logging.info(f"Prediction: {result}")
        
        return PredictionResponse(
            attrition_prediction=result['attrition_prediction'],
            attrition_label=result['attrition_label'],
            attrition_probability=result['attrition_probability']
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Make predictions for multiple employees in batch.
    
    Returns predictions for all employees with attrition probability.
    """
    try:
        if len(request.employees) == 0:
            raise HTTPException(status_code=400, detail="No employees provided")
        
        logging.info(f"Processing batch prediction for {len(request.employees)} employees")
        
        # Check if model exists
        model_config = PredictionPipelineConfig()
        if not os.path.exists(model_config.model_path):
            raise HTTPException(
                status_code=400,
                detail="Model not found. Please train the model first using /train endpoint."
            )
        
        # Load prediction pipeline
        pipeline = PredictionPipeline(model_config)
        pipeline.load_artifacts()
        
        # Convert employees to DataFrame
        employees_list = [emp.dict() for emp in request.employees]
        employees_df = pd.DataFrame(employees_list)
        
        # Make predictions
        results_df = pipeline.predict(employees_df)
        
        # Format predictions
        predictions = []
        for idx, row in results_df.iterrows():
            predictions.append({
                'employee_index': int(idx),
                'attrition_prediction': int(row['attrition_prediction']),
                'attrition_label': row['attrition_label'],
                'attrition_probability': float(row['attrition_probability'])
            })
        
        # Calculate overall attrition rate
        attrition_rate = sum(p['attrition_prediction'] for p in predictions) / len(predictions)
        
        logging.info(f"Batch prediction completed. Attrition rate: {attrition_rate:.2%}")
        
        return BatchPredictionResponse(
            predictions=predictions,
            timestamp=datetime.now().isoformat(),
            total_records=len(predictions),
            attrition_rate=attrition_rate
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Batch prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/csv", tags=["Prediction"])
async def predict_csv(file: UploadFile = File(...)):
    """
    Upload a CSV file and get predictions for all employees.
    
    Expected CSV columns match EmployeeData fields.
    Returns CSV file with predictions appended.
    """
    try:
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="File must be CSV format")
        
        logging.info(f"Processing CSV file: {file.filename}")
        
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        # Check if model exists
        model_config = PredictionPipelineConfig()
        if not os.path.exists(model_config.model_path):
            raise HTTPException(
                status_code=400,
                detail="Model not found. Please train the model first using /train endpoint."
            )
        
        # Load prediction pipeline
        pipeline = PredictionPipeline(model_config)
        pipeline.load_artifacts()
        
        # Make predictions
        results_df = pipeline.predict(df)
        
        # Return as CSV
        output = io.StringIO()
        results_df.to_csv(output, index=False)
        
        logging.info(f"CSV predictions completed for {len(results_df)} employees")
        
        return JSONResponse(
            content={
                "message": "Predictions completed successfully",
                "total_records": len(results_df),
                "attrition_rate": float(results_df['attrition_prediction'].mean()),
                "sample": results_df[['Age', 'Department', 'JobRole', 'attrition_label', 'attrition_probability']].head(5).to_dict('records')
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"CSV prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/report", tags=["Model"])
async def get_model_report():
    """
    Get the model evaluation report from the last training.
    
    Returns the detailed metrics comparison of all trained models.
    """
    try:
        report_path = os.path.join("artifacts", "model_report.txt")
        
        if not os.path.exists(report_path):
            raise HTTPException(
                status_code=404,
                detail="Model report not found. Please train the model first."
            )
        
        with open(report_path, 'r') as f:
            report_content = f.read()
        
        logging.info("Model report retrieved")
        
        return {
            "report": report_content,
            "timestamp": datetime.fromtimestamp(os.path.getmtime(report_path)).isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Failed to get model report: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/model", tags=["Model"])
async def delete_model():
    """
    Delete the trained model and preprocessor artifacts.
    
    Use with caution - this will require retraining to make predictions.
    """
    try:
        model_config = PredictionPipelineConfig()
        
        deleted_files = []
        
        if os.path.exists(model_config.model_path):
            os.remove(model_config.model_path)
            deleted_files.append(model_config.model_path)
            logging.info(f"Deleted model: {model_config.model_path}")
        
        if os.path.exists(model_config.preprocessor_path):
            os.remove(model_config.preprocessor_path)
            deleted_files.append(model_config.preprocessor_path)
            logging.info(f"Deleted preprocessor: {model_config.preprocessor_path}")
        
        return {
            "message": "Model artifacts deleted successfully",
            "deleted_files": deleted_files,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logging.error(f"Failed to delete model: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# Error Handlers
# ============================================================

@app.exception_handler(CustomException)
async def custom_exception_handler(request, exc):
    """Handle custom exceptions."""
    logging.error(f"CustomException: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logging.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


if __name__ == "__main__":
    import uvicorn
    
    logging.info("Starting FastAPI server...")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
