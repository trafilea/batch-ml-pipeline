"""
Unit tests for training module
"""
import pytest
import numpy as np
import pandas as pd
from src.training.train import ModelTrainer

def test_model_trainer_initialization():
    config = {'model_type': 'xgboost'}
    trainer = ModelTrainer(config)
    assert trainer.config == config
    assert trainer.model is None

def test_data_loading():
    # Create sample data
    df = pd.DataFrame({
        'feature1': np.random.randn(100),
        'feature2': np.random.randn(100),
        'target': np.random.randn(100)
    })
    df.to_parquet('/tmp/test_data.parquet')
    
    config = {}
    trainer = ModelTrainer(config)
    loaded_df = trainer.load_data('/tmp/test_data.parquet')
    
    assert len(loaded_df) == 100
    assert 'target' in loaded_df.columns
