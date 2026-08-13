# Employee Attrition Prediction - FastAPI

A production-ready REST API for training and making predictions on employee attrition using machine learning.

## Features

- 🚀 **Full ML Pipeline**: Data ingestion, transformation, training, and prediction
- 📊 **Multiple Models**: Trains LogisticRegression, RandomForest, and XGBoost
- 🎯 **Automatic Model Selection**: Selects best model by ROC-AUC score
- 🔄 **Batch Predictions**: Process multiple employees at once
- 📁 **CSV Support**: Upload CSV files for batch predictions
- 📝 **Interactive Docs**: Swagger UI and ReDoc documentation
- ✅ **Error Handling**: Comprehensive error handling and logging
- 🧪 **Well Tested**: 34 unit tests covering all components

## Quick Start

### 1. Install Dependencies

```bash
# Activate virtual environment
.\venv\Scripts\activate

# Install FastAPI and related packages
pip install -r requirements.txt
```

### 2. Train the Model

```bash
# Option 1: Via API (Recommended)
# Start the API server first, then make a POST request to /train

# Option 2: Via CLI
python -m src.pipeline.train_pipeline
```

### 3. Start the API Server

```bash
# Activate venv first
.\venv\Scripts\activate

# Start the FastAPI server
python app.py

# Or using uvicorn directly
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

The server will start on `http://localhost:8000`

## API Documentation

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## API Endpoints

### Health & Status

#### `GET /`
Root endpoint - API status check
```bash
curl http://localhost:8000/
```

#### `GET /health`
Health check endpoint
```bash
curl http://localhost:8000/health
```

#### `GET /model/info`
Get information about the trained model
```bash
curl http://localhost:8000/model/info
```

#### `GET /train/status`
Get the status of training
```bash
curl http://localhost:8000/train/status
```

### Training

#### `POST /train`
Start model training in background
```bash
curl -X POST http://localhost:8000/train
```

**Response:**
```json
{
  "status": "started",
  "message": "Model training started. Check status periodically.",
  "timestamp": "2024-08-13T10:30:45.123456",
  "artifacts": null
}
```

### Predictions

#### `POST /predict/single`
Predict for a single employee
```bash
curl -X POST http://localhost:8000/predict/single \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 35,
    "BusinessTravel": "Travel_Rarely",
    "DailyRate": 1102,
    "Department": "Sales",
    "DistanceFromHome": 1,
    "Education": 2,
    "EducationField": "Life Sciences",
    "EnvironmentSatisfaction": 2,
    "Gender": "Female",
    "HourlyRate": 94,
    "JobInvolvement": 3,
    "JobLevel": 2,
    "JobRole": "Sales Executive",
    "JobSatisfaction": 4,
    "MaritalStatus": "Single",
    "MonthlyIncome": 5993,
    "MonthlyRate": 19479,
    "NumCompaniesWorked": 8,
    "OverTime": "Yes",
    "PercentSalaryHike": 11,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 1,
    "StockOptionLevel": 0,
    "TotalWorkingYears": 8,
    "TrainingTimesLastYear": 0,
    "WorkLifeBalance": 1,
    "YearsAtCompany": 6,
    "YearsInCurrentRole": 4,
    "YearsSinceLastPromotion": 0,
    "YearsWithCurrManager": 5
  }'
```

**Response:**
```json
{
  "attrition_prediction": 1,
  "attrition_label": "Yes",
  "attrition_probability": 0.73
}
```

#### `POST /predict/batch`
Predict for multiple employees
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "employees": [
      { ... employee 1 data ... },
      { ... employee 2 data ... },
      { ... employee 3 data ... }
    ]
  }'
```

**Response:**
```json
{
  "predictions": [
    {
      "employee_index": 0,
      "attrition_prediction": 1,
      "attrition_label": "Yes",
      "attrition_probability": 0.73
    },
    {
      "employee_index": 1,
      "attrition_prediction": 0,
      "attrition_label": "No",
      "attrition_probability": 0.25
    }
  ],
  "timestamp": "2024-08-13T10:35:20.456789",
  "total_records": 2,
  "attrition_rate": 0.5
}
```

#### `POST /predict/csv`
Upload CSV file for batch predictions
```bash
curl -X POST http://localhost:8000/predict/csv \
  -F "file=@employees.csv"
```

**Response:**
```json
{
  "message": "Predictions completed successfully",
  "total_records": 100,
  "attrition_rate": 0.16,
  "sample": [
    {
      "Age": 35,
      "Department": "Sales",
      "JobRole": "Sales Executive",
      "attrition_label": "Yes",
      "attrition_probability": 0.73
    }
  ]
}
```

### Model Management

#### `GET /model/report`
Get the detailed model evaluation report
```bash
curl http://localhost:8000/model/report
```

#### `DELETE /model`
Delete the trained model (requires retraining)
```bash
curl -X DELETE http://localhost:8000/model
```

## Python Client Example

```python
import requests
import json

# API base URL
BASE_URL = "http://localhost:8000"

# Single prediction
employee_data = {
    "Age": 35,
    "BusinessTravel": "Travel_Rarely",
    "DailyRate": 1102,
    "Department": "Sales",
    # ... rest of fields
}

response = requests.post(
    f"{BASE_URL}/predict/single",
    json=employee_data
)
prediction = response.json()
print(f"Attrition Risk: {prediction['attrition_label']}")
print(f"Probability: {prediction['attrition_probability']:.2%}")

# Batch prediction
employees = [employee_data, employee_data]
response = requests.post(
    f"{BASE_URL}/predict/batch",
    json={"employees": employees}
)
batch_results = response.json()
print(f"Attrition Rate: {batch_results['attrition_rate']:.2%}")

# Train model
response = requests.post(f"{BASE_URL}/train")
print("Training started in background")

# Check training status
response = requests.get(f"{BASE_URL}/train/status")
status = response.json()
print(f"Training in progress: {status['training_in_progress']}")
```

## Docker Deployment (Optional)

Create `Dockerfile`:
```dockerfile
FROM python:3.11

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t attrition-api .
docker run -p 8000:8000 attrition-api
```

## Environment Variables

```bash
# Optional - customize paths
# MODEL_PATH=path/to/model.pkl
# PREPROCESSOR_PATH=path/to/preprocessor.pkl
# LOG_LEVEL=INFO
```

## Project Structure

```
employee_attrition/
├── app.py                          # FastAPI application
├── requirements.txt                # Python dependencies
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   ├── pipeline/
│   │   ├── train_pipeline.py
│   │   └── predict_pipeline.py
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
├── tests/                          # Unit tests
├── data/                           # Data files
│   ├── train.csv
│   ├── test.csv
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
└── artifacts/                      # Model artifacts
    ├── model.pkl
    ├── preprocessor.pkl
    └── model_report.txt
```

## Testing

Run all tests:
```bash
pytest tests/ -v
```

Run specific test file:
```bash
pytest tests/test_data.py -v
```

Run with coverage:
```bash
pytest tests/ --cov=src
```

## API Performance

- **Single Prediction**: ~50-100ms
- **Batch Prediction (100 employees)**: ~500-800ms
- **Model Training**: ~2-5 minutes (depending on data size)

## Error Handling

All endpoints return appropriate HTTP status codes:
- `200`: Success
- `400`: Bad request (invalid input)
- `404`: Resource not found
- `409`: Conflict (e.g., training already in progress)
- `500`: Server error

Error responses include detailed messages:
```json
{
  "detail": "Model not found. Please train the model first using /train endpoint."
}
```

## Best Practices

1. **Train regularly**: Keep the model updated with new data
2. **Monitor predictions**: Track attrition predictions over time
3. **Validate inputs**: Ensure input data matches expected schema
4. **Use batch predictions**: For multiple employees, use /predict/batch instead of multiple /predict/single calls
5. **Check model info**: Verify model exists before making predictions

## Troubleshooting

### Model not found error
```
Error: Model not found. Please train the model first using /train endpoint.
```
**Solution**: Call `POST /train` endpoint to train the model

### Port 8000 already in use
```bash
# Use a different port
uvicorn app:app --port 8001
```

### Training timeout
- Training runs in background. Check status with `GET /train/status`
- Large datasets may take longer

## Support & Documentation

- API Docs: http://localhost:8000/docs
- GitHub Issues: [Link to repo]
- Email: [support email]

## License

MIT License - see LICENSE file for details
