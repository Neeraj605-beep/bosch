"""
Data Preparation Configuration
Configuration for XGBoost + Physics Features pipeline
"""

import pandas as pd
from datetime import datetime, timedelta

class DataPrepConfig:
    """Configuration for data preparation pipeline"""
    
    # Competition parameters
    PREDICTION_HORIZON = 180  # 3 hours = 180 minutes
    PREDICTION_INTERVAL = 10  # 10-minute intervals
    
    # Target variable
    TARGET_SENSOR = "B205WC000.AM02"  # Chilled water return temperature
    TARGET_COLUMN = "B205WC000.AM02"
    
    # Data paths
    CONSOLIDATED_DIR = "/home/inamdar/kaggle/elias_aifbo/data_preparation/consolidated"
    TRAIN_DATA_PATH = "/home/inamdar/kaggle/elias_aifbo/data_preparation/consolidated/train_consolidated.parquet"
    TEST_DATA_PATH = "/home/inamdar/kaggle/elias_aifbo/data_preparation/consolidated/test_consolidated.parquet"
    METADATA_PATH = "/home/inamdar/kaggle/elias_aifbo/data_preparation/consolidated/metadata.parquet"
    
    # Output paths
    PROCESSED_DIR = "/home/inamdar/kaggle/elias_aifbo/data_preparation/processed"
    FEATURES_DIR = "/home/inamdar/kaggle/elias_aifbo/data_preparation/features"
    
    # Time ranges
    TRAIN_START = "2025-01-01"
    TRAIN_END = "2025-05-31"
    TEST_START = "2025-06-01"
    TEST_END = "2025-07-31"
    
    # Physics-based sensor groups (from analysis)
    PHYSICS_SENSORS = {
        'temperature_sensors': [
            'B205WC000.AM02',  # Target - chilled water return temp
            'B205WC000.AM01',  # Chilled water supply temp
            'B205RC001.AM22',  # Return air temperature
            'B205RC001.AM21',  # Supply air temperature
        ],
        
        'flow_sensors': [
            'B205WC000.AM03',  # Water flow rate
            'B205RC001.AM23',  # Air flow rate
        ],
        
        'pressure_sensors': [
            'B205WC000.AM04',  # Water pressure
            'B205RC001.AM24',  # Air pressure
        ],
        
        'control_sensors': [
            'B205WC000.AO01',  # Pump control
            'B205WC000.AO02',  # Valve control
            'B205RC001.AO01',  # Damper control
        ],
        
        'weather_sensors': [
            'B106WS001.AM01',  # Outside air temperature
            'B106WS001.AM02',  # Humidity
            'B106WS001.AM03',  # Solar radiation
        ]
    }
    
    # Feature engineering parameters
    TEMPERATURE_DELTA_FEATURES = [
        ('B205WC000.AM02', 'B205WC000.AM01'),  # Return - Supply (chilled water)
        ('B205RC001.AM22', 'B205RC001.AM21'),  # Return - Supply (air)
        ('B205RC001.AM22', 'B106WS001.AM01'),  # Indoor - Outdoor temp
    ]
    
    # Time-based features
    TIME_FEATURES = ['hour', 'day_of_week', 'month', 'is_weekend']
    
    # Lag features (minutes back)
    LAG_FEATURES = [10, 20, 30, 60, 120, 180]  # Up to 3 hours
    
    # Rolling window features (minutes)
    ROLLING_WINDOWS = [30, 60, 120, 180]  # 30min to 3 hours
    
    # Validation strategy
    VALIDATION_SPLIT = 0.2  # 20% for validation
    TIME_BASED_SPLIT = True  # Use time-based splits
    
    # Data quality parameters
    MAX_MISSING_RATE = 0.1  # 10% max missing values
    OUTLIER_THRESHOLD = 3.0  # 3 standard deviations
    
    # Model training parameters (framework agnostic)
    RANDOM_STATE = 42
    EARLY_STOPPING_PATIENCE = 50