"""FastAPI application for model inference."""

import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

from fastapi import FastAPI, HTTPException, status, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from .predictor import ModelPredictor
from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Collections Score Model API",
    description="API for ML model inference",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor instance
predictor = None

# Pydantic models for request/response
class PredictionRequest(BaseModel):
    """Request model for single prediction."""
    data: Dict[str, Any] = Field(..., description="Input data for prediction")
    
    class Config:
        schema_extra = {
            "example": {
                "data": {
                    "feature1": 1.0,
                    "feature2": "category_A",
                    "feature3": 100
                }
            }
        }

class BatchPredictionRequest(BaseModel):
    """Request model for batch prediction."""
    data: List[Dict[str, Any]] = Field(..., description="List of input data for prediction")
    
    class Config:
        schema_extra = {
            "example": {
                "data": [
                    {
                        "feature1": 1.0,
                        "feature2": "category_A",
                        "feature3": 100
                    },
                    {
                        "feature1": 2.0,
                        "feature2": "category_B",
                        "feature3": 200
                    }
                ]
            }
        }

class PredictionResponse(BaseModel):
    """Response model for predictions."""
    predictions: List[Any] = Field(..., description="Model predictions")
    prediction_proba: Optional[List[List[float]]] = Field(None, description="Prediction probabilities (for classification)")
    model_type: str = Field(..., description="Type of model")
    model_version: str = Field(..., description="Model version")
    input_shape: tuple = Field(..., description="Shape of input data")
    status: str = Field(..., description="Prediction status")
    timestamp: str = Field(..., description="Prediction timestamp")
    processing_time: float = Field(..., description="Processing time in seconds")

class SinglePredictionResponse(BaseModel):
    """Response model for single prediction."""
    prediction: Any = Field(..., description="Model prediction")
    prediction_proba: Optional[List[float]] = Field(None, description="Prediction probabilities (for classification)")
    model_type: str = Field(..., description="Type of model")
    model_version: str = Field(..., description="Model version")
    status: str = Field(..., description="Prediction status")
    timestamp: str = Field(..., description="Prediction timestamp")
    processing_time: float = Field(..., description="Processing time in seconds")

class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="API status")
    timestamp: str = Field(..., description="Current timestamp")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_info: Optional[Dict[str, Any]] = Field(None, description="Model information")

class ErrorResponse(BaseModel):
    """Response model for errors."""
    error: str = Field(..., description="Error message")
    status: str = Field(..., description="Error status")
    timestamp: str = Field(..., description="Error timestamp")

def get_predictor() -> ModelPredictor:
    """Get or initialize the predictor instance."""
    global predictor
    if predictor is None:
        # Try to load the latest model
        model_dir = Path(Config.MODELS_DIR)
        if model_dir.exists():
            model_files = list(model_dir.glob("*.joblib"))
            if model_files:
                latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
                predictor = ModelPredictor(str(latest_model))
                logger.info(f"Loaded model: {latest_model}")
            else:
                logger.warning("No model files found. Model predictor not initialized.")
        else:
            logger.warning("Models directory does not exist. Model predictor not initialized.")
    
    return predictor

@app.on_event("startup")
async def startup_event():
    """Initialize the API on startup."""
    logger.info("Starting ML Demo API")
    get_predictor()

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "ML Demo API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    start_time = time.time()
    predictor_instance = get_predictor()
    
    model_loaded = predictor_instance.model is not None
    model_info = predictor_instance.get_model_info() if model_loaded else None
    
    processing_time = time.time() - start_time
    
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        model_loaded=model_loaded,
        model_info=model_info
    )

@app.get("/model/info", response_model=Dict[str, Any])
async def get_model_info():
    """Get model information."""
    predictor_instance = get_predictor()
    
    if predictor_instance.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No model is currently loaded"
        )
    
    return predictor_instance.get_model_info()

@app.post("/predict", response_model=SinglePredictionResponse)
async def predict_single(request: PredictionRequest):
    """Make a single prediction."""
    start_time = time.time()
    predictor_instance = get_predictor()
    
    if predictor_instance.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No model is currently loaded"
        )
    
    try:
        result = predictor_instance.predict_single(request.data)
        processing_time = time.time() - start_time
        
        if result["status"] == "error":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=result["error"]
            )
        
        return SinglePredictionResponse(
            prediction=result["prediction"],
            prediction_proba=result.get("prediction_proba"),
            model_type=result["model_type"],
            model_version=result["model_version"],
            status=result["status"],
            timestamp=datetime.now().isoformat(),
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )

@app.post("/predict/batch", response_model=PredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """Make batch predictions."""
    start_time = time.time()
    predictor_instance = get_predictor()
    
    if predictor_instance.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No model is currently loaded"
        )
    
    try:
        result = predictor_instance.predict(request.data)
        processing_time = time.time() - start_time
        
        if result["status"] == "error":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=result["error"]
            )
        
        return PredictionResponse(
            predictions=result["predictions"],
            prediction_proba=result.get("prediction_proba"),
            model_type=result["model_type"],
            model_version=result["model_version"],
            input_shape=result["input_shape"],
            status=result["status"],
            timestamp=datetime.now().isoformat(),
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )

@app.post("/model/load")
async def load_model(model_path: str):
    """Load a specific model."""
    try:
        global predictor
        predictor = ModelPredictor(model_path)
        
        return {
            "message": f"Model loaded successfully from {model_path}",
            "model_info": predictor.get_model_info(),
            "timestamp": datetime.now().isoformat()
        }
        
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model file not found: {model_path}"
        )
    except Exception as e:
        logger.error(f"Model loading error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load model: {str(e)}"
        )

@app.get("/metrics")
async def get_metrics():
    """Get API metrics."""
    predictor_instance = get_predictor()
    
    metrics = {
        "api_status": "running",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": predictor_instance.model is not None,
    }
    
    if predictor_instance.model is not None:
        model_info = predictor_instance.get_model_info()
        metrics.update({
            "model_type": model_info["model_type"],
            "model_version": model_info["model_version"],
            "n_features": model_info["n_features"],
        })
    
    return metrics

if __name__ == "__main__":
    uvicorn.run(
        "src.inference.api:app",
        host=Config.API_HOST,
        port=Config.API_PORT,
        reload=True,
        log_level="info"
    )
