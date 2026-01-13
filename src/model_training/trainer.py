"""Model training utilities for ML demo project."""

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Dict, Any, Tuple, Optional

from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ModelTrainer:
    """Class for training and evaluating ML models."""
    
    def __init__(self, model_type: str = "classifier"):
        """Initialize ModelTrainer.
        
        Args:
            model_type: Type of model ('classifier' or 'regressor')
        """
        self.model_type = model_type
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_columns = None
        self.target_column = None
        
        Config.ensure_directories()
        
        # Set up MLflow
        mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME)
        
    def prepare_data(self, df: pd.DataFrame, target_column: str,
                    feature_columns: Optional[list] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Prepare data for training.
        
        Args:
            df: Input DataFrame
            target_column: Name of target column
            feature_columns: List of feature column names
            
        Returns:
            Tuple of (features, target)
        """
        logger.info("Preparing data for training")
        
        self.target_column = target_column
        
        if feature_columns:
            self.feature_columns = feature_columns
        else:
            self.feature_columns = [col for col in df.columns if col != target_column]
        
        # Extract features and target
        X = df[self.feature_columns].copy()
        y = df[target_column].copy()
        
        # Handle categorical variables
        for col in X.select_dtypes(include=['object']).columns:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
            else:
                X[col] = self.label_encoders[col].transform(X[col].astype(str))
        
        # Handle target encoding for classification
        if self.model_type == "classifier" and y.dtype == 'object':
            if 'target' not in self.label_encoders:
                self.label_encoders['target'] = LabelEncoder()
                y = self.label_encoders['target'].fit_transform(y)
            else:
                y = self.label_encoders['target'].transform(y)
        
        logger.info(f"Data prepared. Features shape: {X.shape}, Target shape: {y.shape}")
        
        return X, y
    
    def split_data(self, X: pd.DataFrame, y: pd.Series,
                   test_size: float = None, random_state: int = None) -> Tuple:
        """Split data into train and test sets.
        
        Args:
            X: Features
            y: Target
            test_size: Proportion of test set
            random_state: Random state for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        test_size = test_size or Config.TEST_SIZE
        random_state = random_state or Config.RANDOM_STATE
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y if self.model_type == "classifier" else None
        )
        
        logger.info(f"Data split. Train: {X_train.shape}, Test: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple:
        """Scale features using StandardScaler.
        
        Args:
            X_train: Training features
            X_test: Test features
            
        Returns:
            Tuple of (X_train_scaled, X_test_scaled)
        """
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        logger.info("Features scaled using StandardScaler")
        
        return X_train_scaled, X_test_scaled
    
    def create_model(self, **kwargs) -> None:
        """Create model based on model type.
        
        Args:
            **kwargs: Model parameters
        """
        if self.model_type == "classifier":
            self.model = RandomForestClassifier(
                n_estimators=kwargs.get('n_estimators', 100),
                random_state=Config.RANDOM_STATE,
                **{k: v for k, v in kwargs.items() if k != 'n_estimators'}
            )
        elif self.model_type == "regressor":
            self.model = RandomForestRegressor(
                n_estimators=kwargs.get('n_estimators', 100),
                random_state=Config.RANDOM_STATE,
                **{k: v for k, v in kwargs.items() if k != 'n_estimators'}
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        logger.info(f"Created {self.model_type} model")
    
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Train the model.
        
        Args:
            X_train: Training features
            y_train: Training target
        """
        if self.model is None:
            self.create_model()
        
        logger.info("Starting model training")
        self.model.fit(X_train, y_train)
        logger.info("Model training completed")
    
    def evaluate_model(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Evaluate model performance.
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        y_pred = self.model.predict(X_test)
        
        metrics = {}
        
        if self.model_type == "classifier":
            metrics["accuracy"] = accuracy_score(y_test, y_pred)
            metrics["classification_report"] = classification_report(y_test, y_pred)
        else:
            metrics["mse"] = mean_squared_error(y_test, y_pred)
            metrics["rmse"] = mean_squared_error(y_test, y_pred, squared=False)
        
        logger.info(f"Model evaluation completed. Metrics: {metrics}")
        
        return metrics
    
    def hyperparameter_tuning(self, X_train: pd.DataFrame, y_train: pd.Series,
                            param_grid: Optional[Dict] = None) -> None:
        """Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            X_train: Training features
            y_train: Training target
            param_grid: Parameter grid for tuning
        """
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        
        if self.model is None:
            self.create_model()
        
        logger.info("Starting hyperparameter tuning")
        
        grid_search = GridSearchCV(
            self.model, param_grid, cv=5, scoring='accuracy' if self.model_type == "classifier" else 'neg_mean_squared_error',
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        self.model = grid_search.best_estimator_
        
        logger.info(f"Hyperparameter tuning completed. Best params: {grid_search.best_params_}")
        logger.info(f"Best score: {grid_search.best_score_}")
    
    def save_model(self, model_path: Optional[str] = None) -> str:
        """Save trained model and preprocessing objects.
        
        Args:
            model_path: Path to save model
            
        Returns:
            Path where model was saved
        """
        if model_path is None:
            model_path = Config.MODELS_DIR / f"{Config.MODEL_NAME}_{Config.MODEL_VERSION}.joblib"
        
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'model_type': self.model_type,
            'model_version': Config.MODEL_VERSION
        }
        
        joblib.dump(model_data, model_path)
        logger.info(f"Model saved to: {model_path}")
        
        return str(model_path)
    
    def load_model(self, model_path: str) -> None:
        """Load trained model and preprocessing objects.
        
        Args:
            model_path: Path to saved model
        """
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model_data = joblib.load(model_path)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_columns = model_data['feature_columns']
        self.target_column = model_data['target_column']
        self.model_type = model_data['model_type']
        
        logger.info(f"Model loaded from: {model_path}")
    
    def train_with_mlflow(self, df: pd.DataFrame, target_column: str,
                         feature_columns: Optional[list] = None,
                         hyperparameter_tuning: bool = False) -> Dict[str, Any]:
        """Train model with MLflow tracking.
        
        Args:
            df: Input DataFrame
            target_column: Name of target column
            feature_columns: List of feature column names
            hyperparameter_tuning: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary of evaluation metrics
        """
        with mlflow.start_run() as run:
            # Log parameters
            mlflow.log_param("model_type", self.model_type)
            mlflow.log_param("model_version", Config.MODEL_VERSION)
            mlflow.log_param("random_state", Config.RANDOM_STATE)
            
            # Prepare data
            X, y = self.prepare_data(df, target_column, feature_columns)
            X_train, X_test, y_train, y_test = self.split_data(X, y)
            X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
            
            # Hyperparameter tuning
            if hyperparameter_tuning:
                self.hyperparameter_tuning(X_train_scaled, y_train)
                mlflow.log_param("hyperparameter_tuning", True)
            else:
                self.create_model()
                mlflow.log_param("hyperparameter_tuning", False)
            
            # Train model
            self.train_model(X_train_scaled, y_train)
            
            # Evaluate model
            metrics = self.evaluate_model(X_test_scaled, y_test)
            
            # Log metrics
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(key, value)
            
            # Log model
            mlflow.sklearn.log_model(
                self.model,
                "model",
                registered_model_name=Config.MODEL_NAME
            )
            
            # Save model locally
            model_path = self.save_model()
            mlflow.log_artifact(model_path, "model_artifact")
            
            logger.info(f"MLflow run completed. Run ID: {run.info.run_id}")
            
            return metrics
