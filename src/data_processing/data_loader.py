"""Data loading utilities for ML demo project."""

import pandas as pd
from pathlib import Path
from typing import Optional, Union, Dict, Any

from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataLoader:
    """Class for loading and validating data."""
    
    def __init__(self):
        """Initialize DataLoader."""
        Config.ensure_directories()
        
    def load_csv(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load CSV file.
        
        Args:
            file_path: Path to CSV file
            **kwargs: Additional arguments for pd.read_csv
            
        Returns:
            Loaded DataFrame
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
            
        logger.info(f"Loading CSV file: {file_path}")
        df = pd.read_csv(file_path, **kwargs)
        logger.info(f"Loaded DataFrame with shape: {df.shape}")
        
        return df
    
    def load_json(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load JSON file.
        
        Args:
            file_path: Path to JSON file
            **kwargs: Additional arguments for pd.read_json
            
        Returns:
            Loaded DataFrame
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
            
        logger.info(f"Loading JSON file: {file_path}")
        df = pd.read_json(file_path, **kwargs)
        logger.info(f"Loaded DataFrame with shape: {df.shape}")
        
        return df
    
    def load_parquet(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load Parquet file.
        
        Args:
            file_path: Path to Parquet file
            **kwargs: Additional arguments for pd.read_parquet
            
        Returns:
            Loaded DataFrame
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
            
        logger.info(f"Loading Parquet file: {file_path}")
        df = pd.read_parquet(file_path, **kwargs)
        logger.info(f"Loaded DataFrame with shape: {df.shape}")
        
        return df
    
    def save_data(self, df: pd.DataFrame, file_path: Union[str, Path], 
                  format: str = "csv", **kwargs) -> None:
        """Save DataFrame to file.
        
        Args:
            df: DataFrame to save
            file_path: Output file path
            format: File format ('csv', 'json', 'parquet')
            **kwargs: Additional arguments for save function
        """
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving DataFrame to {format} file: {file_path}")
        
        if format.lower() == "csv":
            df.to_csv(file_path, index=False, **kwargs)
        elif format.lower() == "json":
            df.to_json(file_path, **kwargs)
        elif format.lower() == "parquet":
            df.to_parquet(file_path, index=False, **kwargs)
        else:
            raise ValueError(f"Unsupported format: {format}")
            
        logger.info(f"Successfully saved DataFrame to: {file_path}")
    
    def validate_data(self, df: pd.DataFrame, 
                     required_columns: Optional[list] = None) -> Dict[str, Any]:
        """Validate DataFrame structure and content.
        
        Args:
            df: DataFrame to validate
            required_columns: List of required column names
            
        Returns:
            Validation results dictionary
        """
        validation_results = {
            "shape": df.shape,
            "columns": list(df.columns),
            "dtypes": df.dtypes.to_dict(),
            "null_counts": df.isnull().sum().to_dict(),
            "memory_usage": df.memory_usage(deep=True).sum(),
            "is_valid": True,
            "errors": []
        }
        
        # Check for required columns
        if required_columns:
            missing_columns = set(required_columns) - set(df.columns)
            if missing_columns:
                validation_results["is_valid"] = False
                validation_results["errors"].append(
                    f"Missing required columns: {missing_columns}"
                )
        
        # Check for completely empty rows
        empty_rows = df.isnull().all(axis=1).sum()
        if empty_rows > 0:
            validation_results["errors"].append(
                f"Found {empty_rows} completely empty rows"
            )
        
        # Check for duplicate rows
        duplicate_rows = df.duplicated().sum()
        if duplicate_rows > 0:
            validation_results["errors"].append(
                f"Found {duplicate_rows} duplicate rows"
            )
        
        logger.info(f"Data validation completed. Valid: {validation_results['is_valid']}")
        
        return validation_results
