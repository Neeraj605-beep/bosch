"""
Data Loading and Preprocessing Pipeline
Handles loading, cleaning, and basic preprocessing of sensor data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from config import DataPrepConfig

class DataLoader:
    """Handles data loading and basic preprocessing"""
    
    def __init__(self, config=None):
        self.config = config or DataPrepConfig()
        
    def load_train_data(self):
        """Load and preprocess training data from consolidated file"""
        print("Loading training data...")
        
        # Load consolidated data
        df = pd.read_parquet(self.config.TRAIN_DATA_PATH)
        print(f"Loaded {len(df):,} rows, {len(df.columns):,} columns")
        
        # Basic preprocessing
        df = self._preprocess_dataframe(df)
        
        # Filter time range
        df = self._filter_time_range(df, self.config.TRAIN_START, self.config.TRAIN_END)
        
        print(f"After preprocessing: {len(df):,} rows")
        return df
    
    def load_test_data(self):
        """Load and preprocess test data from consolidated file"""
        print("Loading test data...")
        
        try:
            # Load consolidated test data
            df = pd.read_parquet(self.config.TEST_DATA_PATH)
            print(f"Loaded {len(df):,} rows, {len(df.columns):,} columns")
            
            # Basic preprocessing
            df = self._preprocess_dataframe(df)
            
            print(f"After preprocessing: {len(df):,} rows")
            return df
            
        except Exception as e:
            print(f"Test data not available: {e}")
            return None
    
    def load_metadata(self):
        """Load sensor metadata"""
        print("Loading metadata...")
        
        metadata = pd.read_parquet(self.config.METADATA_PATH)
        print(f"Loaded metadata for {len(metadata):,} sensors")
        
        return metadata
    
    def _preprocess_dataframe(self, df):
        """Basic preprocessing steps"""
        
        # Ensure timestamp is datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Remove completely empty columns
        empty_cols = df.columns[df.isnull().all()].tolist()
        if empty_cols:
            print(f"Removing {len(empty_cols)} empty columns")
            df = df.drop(columns=empty_cols)
        
        return df
    
    def _filter_time_range(self, df, start_date, end_date):
        """Filter dataframe by time range"""
        
        if 'timestamp' not in df.columns:
            return df
            
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        mask = (df['timestamp'] >= start_dt) & (df['timestamp'] <= end_dt)
        return df[mask].copy()
    
    def get_physics_sensors(self):
        """Get list of all physics-relevant sensors"""
        
        all_sensors = []
        for sensor_group in self.config.PHYSICS_SENSORS.values():
            all_sensors.extend(sensor_group)
        
        return list(set(all_sensors))
    
    def filter_physics_sensors(self, df):
        """Filter dataframe to only include physics-relevant sensors"""
        
        physics_sensors = self.get_physics_sensors()
        
        # Include timestamp and any physics sensors that exist in data
        available_cols = ['timestamp'] if 'timestamp' in df.columns else []
        available_sensors = [col for col in physics_sensors if col in df.columns]
        
        final_cols = available_cols + available_sensors
        
        print(f"Filtering to {len(available_sensors)} physics sensors from {len(physics_sensors)} total")
        
        return df[final_cols].copy()


class DataCleaner:
    """Handles data cleaning and quality checks"""
    
    def __init__(self, config=None):
        self.config = config or DataPrepConfig()
    
    def clean_data(self, df):
        """Apply comprehensive data cleaning"""
        
        print("Starting data cleaning...")
        original_rows = len(df)
        
        # 1. Handle missing values
        df = self._handle_missing_values(df)
        
        # 2. Remove outliers
        df = self._remove_outliers(df)
        
        # 3. Ensure data types
        df = self._fix_data_types(df)
        
        print(f"Cleaning complete: {original_rows:,} -> {len(df):,} rows ({(len(df)/original_rows)*100:.1f}% retained)")
        
        return df
    
    def _handle_missing_values(self, df):
        """Handle missing values in sensor data"""
        
        print("Handling missing values...")
        
        # Calculate missing rates
        missing_rates = df.isnull().mean()
        
        # Remove sensors with too many missing values
        high_missing = missing_rates[missing_rates > self.config.MAX_MISSING_RATE].index.tolist()
        if 'timestamp' in high_missing:
            high_missing.remove('timestamp')
        
        if high_missing:
            print(f"Removing {len(high_missing)} sensors with >{self.config.MAX_MISSING_RATE*100}% missing values")
            df = df.drop(columns=high_missing)
        
        # Forward fill remaining missing values (typical for sensor data)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(method='ffill')
        
        # Backward fill any remaining
        df[numeric_cols] = df[numeric_cols].fillna(method='bfill')
        
        return df
    
    def _remove_outliers(self, df):
        """Remove statistical outliers"""
        
        print("Removing outliers...")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col in df.columns:
                # Calculate z-scores
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                
                # Remove extreme outliers
                outlier_mask = z_scores > self.config.OUTLIER_THRESHOLD
                df.loc[outlier_mask, col] = np.nan
        
        # Remove rows with too many outliers
        outlier_count = df.isnull().sum(axis=1)
        max_outliers = len(numeric_cols) * 0.5  # 50% of sensors can be outliers
        df = df[outlier_count <= max_outliers].copy()
        
        # Fill remaining outlier-induced missing values
        df[numeric_cols] = df[numeric_cols].fillna(method='ffill').fillna(method='bfill')
        
        return df
    
    def _fix_data_types(self, df):
        """Ensure proper data types"""
        
        # Ensure numeric columns are float
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].astype(np.float32)
        
        return df
    
    def validate_target_variable(self, df):
        """Validate target variable quality"""
        
        target_col = self.config.TARGET_COLUMN
        
        if target_col not in df.columns:
            raise ValueError(f"Target variable {target_col} not found in data")
        
        # Check missing values
        missing_rate = df[target_col].isnull().mean()
        if missing_rate > 0.05:  # 5% threshold for target
            print(f"WARNING: Target variable has {missing_rate*100:.1f}% missing values")
        
        # Check for constant values
        if df[target_col].nunique() < 10:
            print(f"WARNING: Target variable has only {df[target_col].nunique()} unique values")
        
        print(f"Target variable validation complete: {missing_rate*100:.1f}% missing")
        
        return True


def main():
    """Test data loading and cleaning pipeline"""
    
    # Initialize components
    loader = DataLoader()
    cleaner = DataCleaner()
    
    # Load and process training data
    train_df = loader.load_train_data()
    train_df = loader.filter_physics_sensors(train_df)
    train_df = cleaner.clean_data(train_df)
    cleaner.validate_target_variable(train_df)
    
    # Save processed data
    output_path = "/home/inamdar/kaggle/elias_aifbo/data_preparation/processed/train_cleaned.parquet"
    train_df.to_parquet(output_path, index=False)
    print(f"Saved cleaned training data to {output_path}")
    
    # Load metadata
    metadata = loader.load_metadata()
    print(f"Metadata shape: {metadata.shape}")
    
    print("\nData loading and cleaning pipeline complete!")


if __name__ == "__main__":
    main()