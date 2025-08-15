"""
Generic training script for batch ML models
"""
import os
import json
import argparse
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Generic model trainer for batch predictions"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = None
        self.metrics = {}
        
    def load_data(self, input_path: str) -> pd.DataFrame:
        """Load training data"""
        logger.info(f"Loading data from {input_path}")
        
        if input_path.endswith('.parquet'):
            df = pd.read_parquet(input_path)
        elif input_path.endswith('.csv'):
            df = pd.read_csv(input_path)
        else:
            raise ValueError(f"Unsupported file format: {input_path}")
            
        logger.info(f"Loaded {len(df)} samples with {len(df.columns)} features")
        return df
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features for training"""
        target_col = self.config.get('target_column', 'target')
        feature_cols = [col for col in df.columns if col != target_col]
        
        X = df[feature_cols].values
        y = df[target_col].values
        
        return X, y
    
    def train_model(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train the model"""
        model_type = self.config.get('model_type', 'xgboost')
        
        if model_type == 'xgboost':
            from xgboost import XGBRegressor
            self.model = XGBRegressor(**self.config.get('model_params', {}))
        elif model_type == 'lightgbm':
            from lightgbm import LGBMRegressor
            self.model = LGBMRegressor(**self.config.get('model_params', {}))
        elif model_type == 'random_forest':
            from sklearn.ensemble import RandomForestRegressor
            self.model = RandomForestRegressor(**self.config.get('model_params', {}))
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        logger.info(f"Training {model_type} model...")
        self.model.fit(X_train, y_train)
        
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray):
        """Evaluate model performance"""
        predictions = self.model.predict(X_test)
        
        self.metrics = {
            'rmse': np.sqrt(mean_squared_error(y_test, predictions)),
            'mae': mean_absolute_error(y_test, predictions),
            'r2': r2_score(y_test, predictions)
        }
        
        logger.info(f"Model metrics: {self.metrics}")
        return self.metrics
    
    def save_model(self, output_path: str):
        """Save trained model"""
        os.makedirs(output_path, exist_ok=True)
        model_path = os.path.join(output_path, 'model.pkl')
        joblib.dump(self.model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Save metrics
        metrics_path = os.path.join(output_path, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f)
            
    def run(self, input_path: str, output_path: str):
        """Run complete training pipeline"""
        # Load data
        df = self.load_data(input_path)
        
        # Prepare features
        X, y = self.prepare_features(df)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train model
        self.train_model(X_train, y_train)
        
        # Evaluate
        self.evaluate_model(X_test, y_test)
        
        # Save
        self.save_model(output_path)
        
        # Log to MLflow
        if self.config.get('use_mlflow', True):
            self.log_to_mlflow()
    
    def log_to_mlflow(self):
        """Log model and metrics to MLflow"""
        mlflow.set_tracking_uri(os.environ.get('MLFLOW_TRACKING_URI', 'http://localhost:5000'))
        
        with mlflow.start_run():
            # Log parameters
            mlflow.log_params(self.config.get('model_params', {}))
            
            # Log metrics
            for metric_name, metric_value in self.metrics.items():
                mlflow.log_metric(metric_name, metric_value)
            
            # Log model
            mlflow.sklearn.log_model(self.model, "model")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-path', type=str, required=True)
    parser.add_argument('--output-path', type=str, required=True)
    parser.add_argument('--config', type=str, default='configs/training_config.json')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    # Run training
    trainer = ModelTrainer(config)
    trainer.run(args.input_path, args.output_path)

if __name__ == '__main__':
    main()
