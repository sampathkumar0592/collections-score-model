"""Model prediction utilities for ML demo project."""

import joblib
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Union
import numpy as np

from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ModelPredictor:
    """Class for making predictions with trained models."""
    
    def __init__(self, model_path: str = None):
        """Initialize ModelPredictor.
        
        Args:
            model_path: Path to saved model file
        """
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_columns = None
        self.target_column = None
        self.model_type = None
        self.model_version = None
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path: str) -> None:
        """Load trained model and preprocessing objects.
        
        Args:
            model_path: Path to saved model
        """
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        logger.info(f"Loading model from: {model_path}")
        
        model_data = joblib.load(model_path)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_columns = model_data['feature_columns']
        self.target_column = model_data['target_column']
        self.model_type = model_data['model_type']
        self.model_version = model_data['model_version']
        
        logger.info(f"Model loaded successfully. Type: {self.model_type}, Version: {self.model_version}")
    
    def _validate_input(self, data: Union[Dict, List[Dict]]) -> pd.DataFrame:
        """Validate and prepare input data.
        
        Args:
            data: Input data as dict or list of dicts
            
        Returns:
            Prepared DataFrame
        """
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            raise ValueError("Input data must be a dict or list of dicts")
        
        # Check required features
        missing_features = set(self.feature_columns) - set(df.columns)
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
        
        # Select only required features in correct order
        df = df[self.feature_columns]
        
        return df
    
    def _preprocess_data(self, df: pd.DataFrame) -> np.ndarray:
        """Preprocess input data.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Preprocessed numpy array
        """
        df_processed = df.copy()
        
        # Handle categorical variables
        for col in df_processed.select_dtypes(include=['object']).columns:
            if col in self.label_encoders:
                # Handle unseen categories
                unique_values = set(df_processed[col].unique())
                known_values = set(self.label_encoders[col].classes_)
                unseen_values = unique_values - known_values
                
                if unseen_values:
                    logger.warning(f"Unseen categories in {col}: {unseen_values}")
                    # Map unseen values to -1 (will be handled by model)
                    df_processed[col] = df_processed[col].apply(
                        lambda x: self.label_encoders[col].transform([x])[0] 
                        if x in known_values else -1
                    )
                else:
                    df_processed[col] = self.label_encoders[col].transform(df_processed[col])
        
        # Scale features
        if self.scaler:
            df_processed = pd.DataFrame(
                self.scaler.transform(df_processed),
                columns=df_processed.columns,
                index=df_processed.index
            )
        
        return df_processed.values
    
    def _postprocess_predictions(self, predictions: np.ndarray) -> List:
        """Postprocess model predictions.
        
        Args:
            predictions: Raw model predictions
            
        Returns:
            Postprocessed predictions
        """
        if self.model_type == "classifier" and 'target' in self.label_encoders:
            # Convert numeric predictions back to original labels
            predictions = self.label_encoders['target'].inverse_transform(predictions)
        
        return predictions.tolist()
    
    def predict(self, data: Union[Dict, List[Dict]]) -> Dict[str, Any]:
        """Make predictions on input data.
        
        Args:
            data: Input data as dict or list of dicts
            
        Returns:
            Dictionary containing predictions and metadata
        """
        if self.model is None:
            raise ValueError("No model loaded. Please load a model first.")
        
        try:
            # Validate and prepare input
            df = self._validate_input(data)
            
            # Preprocess data
            X_processed = self._preprocess_data(df)
            
            # Make predictions
            predictions = self.model.predict(X_processed)
            
            # Postprocess predictions
            predictions = self._postprocess_predictions(predictions)
            
            # Get prediction probabilities for classification
            prediction_proba = None
            if self.model_type == "classifier" and hasattr(self.model, 'predict_proba'):
                prediction_proba = self.model.predict_proba(X_processed).tolist()
            
            result = {
                "predictions": predictions,
                "prediction_proba": prediction_proba,
                "model_type": self.model_type,
                "model_version": self.model_version,
                "input_shape": df.shape,
                "status": "success"
            }
            
            logger.info(f"Prediction completed for {len(predictions)} samples")
            
            return result
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            return {
                "predictions": None,
                "prediction_proba": None,
                "model_type": self.model_type,
                "model_version": self.model_version,
                "error": str(e),
                "status": "error"
            }
    
    def predict_single(self, data: Dict) -> Dict[str, Any]:
        """Make prediction for a single sample.
        
        Args:
            data: Single sample as dictionary
            
        Returns:
            Dictionary containing prediction and metadata
        """
        result = self.predict(data)
        
        if result["status"] == "success":
            # Extract single prediction
            result["prediction"] = result["predictions"][0]
            if result["prediction_proba"]:
                result["prediction_proba"] = result["prediction_proba"][0]
            del result["predictions"]
        
        return result
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        if self.model is None:
            return {"error": "No model loaded"}
        
        info = {
            "model_type": self.model_type,
            "model_version": self.model_version,
            "feature_columns": self.feature_columns,
            "target_column": self.target_column,
            "n_features": len(self.feature_columns) if self.feature_columns else 0,
            "model_class": str(type(self.model).__name__),
            "has_scaler": self.scaler is not None,
            "categorical_features": list(self.label_encoders.keys()),
            "status": "loaded"
        }
        
        return info
