"""Configuration management for ML demo project."""

import os
from pathlib import Path
from typing import Dict, Any

class Config:
    """Configuration class for ML project."""
    
    # Project paths
    ROOT_DIR = Path(__file__).parent.parent.parent
    DATA_DIR = ROOT_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "data_raw"
    PROCESSED_DATA_DIR = DATA_DIR / "data_processed"
    EXTERNAL_DATA_DIR = DATA_DIR / "data_external"
    MODELS_DIR = ROOT_DIR / "models"
    LOGS_DIR = ROOT_DIR / "logs"
    
    # Data configuration
    TARGET_COLUMN = "target"
    FEATURE_COLUMNS = []
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    
    # Model configuration
    MODEL_TYPE = "sklearn"  # Options: sklearn, tensorflow, pytorch
    MODEL_NAME = "collections_score_model"
    MODEL_VERSION = "1.0.0"
    
    # API configuration
    API_HOST = "0.0.0.0"
    API_PORT = 8000
    API_WORKERS = 1
    
    # AWS configuration
    AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
    S3_BUCKET = os.getenv("S3_BUCKET", "collections-score-model-bucket")
    
    # MLflow configuration
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    MLFLOW_EXPERIMENT_NAME = "collections-score-experiment"
    
    @classmethod
    def get_paths(cls) -> Dict[str, Path]:
        """Get all project paths as dictionary."""
        return {
            "root": cls.ROOT_DIR,
            "data": cls.DATA_DIR,
            "raw_data": cls.RAW_DATA_DIR,
            "processed_data": cls.PROCESSED_DATA_DIR,
            "external_data": cls.EXTERNAL_DATA_DIR,
            "models": cls.MODELS_DIR,
            "logs": cls.LOGS_DIR,
        }
    
    @classmethod
    def ensure_directories(cls) -> None:
        """Create all necessary directories if they don't exist."""
        for path in cls.get_paths().values():
            path.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_model_config(cls) -> Dict[str, Any]:
        """Get model configuration."""
        return {
            "model_type": cls.MODEL_TYPE,
            "model_name": cls.MODEL_NAME,
            "model_version": cls.MODEL_VERSION,
            "random_state": cls.RANDOM_STATE,
        }
