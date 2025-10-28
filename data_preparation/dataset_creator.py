"""
Dataset Creation for XGBoost Training
Creates properly formatted datasets with time-based splits and validation
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

from config import DataPrepConfig

class DatasetCreator:
    """Creates training datasets with proper time-based validation"""
    
    def __init__(self, config=None):
        self.config = config or DataPrepConfig()
        
    def create_training_dataset(self, df):
        """Create training dataset with 3-hour prediction horizon"""
        
        print("Creating training dataset with 3-hour prediction horizon...")
        
        # Sort by timestamp
        if 'timestamp' in df.columns:
            df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Create target variable (3 hours ahead)
        target_col = self.config.TARGET_COLUMN
        
        if target_col not in df.columns:
            raise ValueError(f"Target column {target_col} not found")
        
        # Shift target 18 periods ahead (18 * 10 min = 180 min = 3 hours)
        prediction_periods = self.config.PREDICTION_HORIZON // 10
        df['target_3h'] = df[target_col].shift(-prediction_periods)
        
        # Remove rows without target (last 3 hours)
        df = df.dropna(subset=['target_3h']).copy()
        
        print(f"Dataset created with {len(df):,} training samples")
        
        return df
    
    def prepare_features_and_target(self, df):
        """Separate features and target, handle missing values"""
        
        print("Preparing features and target...")
        
        # Define target
        target = df['target_3h'].copy()
        
        # Define features (exclude timestamp and target columns)
        exclude_cols = ['timestamp', 'target_3h']
        
        # Also exclude the original target column to prevent leakage
        if self.config.TARGET_COLUMN in df.columns:
            exclude_cols.append(self.config.TARGET_COLUMN)
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        features = df[feature_cols].copy()
        
        # Handle missing values in features
        features = self._handle_feature_missing_values(features)
        
        print(f"Features: {features.shape[1]} columns, {features.shape[0]} rows")
        print(f"Target: {len(target)} values")
        
        return features, target, df['timestamp'].copy() if 'timestamp' in df.columns else None
    
    def _handle_feature_missing_values(self, features):
        """Handle missing values in feature matrix"""
        
        # Calculate missing rates
        missing_rates = features.isnull().mean()
        
        # Remove features with too many missing values
        high_missing = missing_rates[missing_rates > self.config.MAX_MISSING_RATE].index.tolist()
        if high_missing:
            print(f"Removing {len(high_missing)} features with >{self.config.MAX_MISSING_RATE*100}% missing")
            features = features.drop(columns=high_missing)
        
        # Fill remaining missing values
        for col in features.columns:
            if features[col].dtype in ['float32', 'float64', 'int32', 'int64']:
                # Use median for numeric features
                features[col] = features[col].fillna(features[col].median())
            else:
                # Use mode for categorical features
                features[col] = features[col].fillna(features[col].mode()[0] if len(features[col].mode()) > 0 else 0)
        
        return features
    
    def create_time_based_splits(self, df, timestamps):
        """Create time-based train/validation splits"""
        
        print("Creating time-based validation splits...")
        
        if timestamps is None:
            print("No timestamps available, using random split")
            n_samples = len(df)
            val_size = int(n_samples * self.config.VALIDATION_SPLIT)
            train_idx = list(range(n_samples - val_size))
            val_idx = list(range(n_samples - val_size, n_samples))
            
            return [(train_idx, val_idx)]
        
        # Time-based split
        # Use last 20% of time period for validation
        timestamps = pd.to_datetime(timestamps)
        split_time = timestamps.quantile(1 - self.config.VALIDATION_SPLIT)
        
        train_mask = timestamps < split_time
        val_mask = timestamps >= split_time
        
        train_idx = df.index[train_mask].tolist()
        val_idx = df.index[val_mask].tolist()
        
        print(f"Time-based split: {len(train_idx):,} train, {len(val_idx):,} validation")
        print(f"Split time: {split_time}")
        
        return [(train_idx, val_idx)]
    
    def create_cross_validation_splits(self, df, timestamps, n_splits=5):
        """Create time-based cross validation splits"""
        
        print(f"Creating {n_splits}-fold time-based CV splits...")
        
        if timestamps is None:
            # Fallback to regular time series split
            tscv = TimeSeriesSplit(n_splits=n_splits)
            splits = list(tscv.split(df))
        else:
            # Custom time-based splits
            timestamps = pd.to_datetime(timestamps)
            splits = []
            
            # Create splits based on time quantiles
            for i in range(n_splits):
                # Each split uses progressively more data for training
                train_end_quantile = 0.6 + (i * 0.08)  # 60%, 68%, 76%, 84%, 92%
                val_start_quantile = train_end_quantile
                val_end_quantile = min(1.0, train_end_quantile + 0.2)  # 20% for validation
                
                train_end_time = timestamps.quantile(train_end_quantile)
                val_start_time = timestamps.quantile(val_start_quantile)
                val_end_time = timestamps.quantile(val_end_quantile)
                
                train_mask = timestamps <= train_end_time
                val_mask = (timestamps > val_start_time) & (timestamps <= val_end_time)
                
                train_idx = df.index[train_mask].tolist()
                val_idx = df.index[val_mask].tolist()
                
                if len(train_idx) > 0 and len(val_idx) > 0:
                    splits.append((train_idx, val_idx))
        
        print(f"Created {len(splits)} CV splits")
        
        return splits
    
    def save_dataset_splits(self, features, target, timestamps, output_dir):
        """Save dataset splits for training"""
        
        print("Saving dataset splits...")
        
        # Create time-based split
        combined_df = pd.concat([features, target], axis=1)
        splits = self.create_time_based_splits(combined_df, timestamps)
        
        train_idx, val_idx = splits[0]
        
        # Save training set
        train_features = features.iloc[train_idx]
        train_target = target.iloc[train_idx]
        train_timestamps = timestamps.iloc[train_idx] if timestamps is not None else None
        
        train_features.to_parquet(f"{output_dir}/train_features.parquet", index=False)
        train_target.to_frame('target').to_parquet(f"{output_dir}/train_target.parquet", index=False)
        
        if train_timestamps is not None:
            train_timestamps.to_frame('timestamp').to_parquet(f"{output_dir}/train_timestamps.parquet", index=False)
        
        # Save validation set
        val_features = features.iloc[val_idx]
        val_target = target.iloc[val_idx]
        val_timestamps = timestamps.iloc[val_idx] if timestamps is not None else None
        
        val_features.to_parquet(f"{output_dir}/val_features.parquet", index=False)
        val_target.to_frame('target').to_parquet(f"{output_dir}/val_target.parquet", index=False)
        
        if val_timestamps is not None:
            val_timestamps.to_frame('timestamp').to_parquet(f"{output_dir}/val_timestamps.parquet", index=False)
        
        # Save feature metadata
        feature_info = pd.DataFrame({
            'feature_name': features.columns,
            'dtype': [str(features[col].dtype) for col in features.columns],
            'missing_rate': [features[col].isnull().mean() for col in features.columns],
            'unique_values': [features[col].nunique() for col in features.columns]
        })
        
        feature_info.to_csv(f"{output_dir}/feature_metadata.csv", index=False)
        
        print(f"Saved dataset splits to {output_dir}")
        print(f"Training: {len(train_features):,} samples, {len(train_features.columns):,} features")
        print(f"Validation: {len(val_features):,} samples, {len(val_features.columns):,} features")
        
        return {
            'train_size': len(train_features),
            'val_size': len(val_features),
            'n_features': len(train_features.columns),
            'feature_names': list(train_features.columns)
        }


class DatasetValidator:
    """Validates dataset quality for ML training"""
    
    def __init__(self, config=None):
        self.config = config or DataPrepConfig()
    
    def validate_dataset(self, features, target, timestamps=None):
        """Comprehensive dataset validation"""
        
        print("Validating dataset...")
        
        validation_results = {}
        
        # 1. Basic shape validation
        validation_results['n_samples'] = len(features)
        validation_results['n_features'] = len(features.columns)
        validation_results['target_length'] = len(target)
        
        if len(features) != len(target):
            raise ValueError("Feature and target lengths don't match")
        
        # 2. Missing value validation
        feature_missing = features.isnull().mean()
        validation_results['max_feature_missing'] = feature_missing.max()
        validation_results['features_high_missing'] = (feature_missing > 0.1).sum()
        
        target_missing = target.isnull().mean()
        validation_results['target_missing'] = target_missing
        
        # 3. Target variable validation
        validation_results['target_unique'] = target.nunique()
        validation_results['target_std'] = target.std()
        validation_results['target_range'] = target.max() - target.min()
        
        # 4. Feature validation
        numeric_features = features.select_dtypes(include=[np.number]).columns
        validation_results['numeric_features'] = len(numeric_features)
        validation_results['categorical_features'] = len(features.columns) - len(numeric_features)
        
        # 5. Time validation
        if timestamps is not None:
            time_diff = pd.to_datetime(timestamps).diff().dt.total_seconds() / 60
            validation_results['median_time_interval'] = time_diff.median()
            validation_results['time_gaps'] = (time_diff > 15).sum()  # Gaps > 15 minutes
        
        # Print validation summary
        print("\n=== Dataset Validation Summary ===")
        print(f"Samples: {validation_results['n_samples']:,}")
        print(f"Features: {validation_results['n_features']:,}")
        print(f"Target missing: {validation_results['target_missing']:.3f}")
        print(f"Max feature missing: {validation_results['max_feature_missing']:.3f}")
        print(f"Target std: {validation_results['target_std']:.3f}")
        print(f"Target range: {validation_results['target_range']:.3f}")
        
        if timestamps is not None:
            print(f"Median time interval: {validation_results['median_time_interval']:.1f} minutes")
            print(f"Time gaps: {validation_results['time_gaps']:,}")
        
        return validation_results


def main():
    """Test dataset creation pipeline"""
    
    # Load features
    features_path = "/home/inamdar/kaggle/elias_aifbo/data_preparation/features/train_physics_features.parquet"
    
    try:
        df = pd.read_parquet(features_path)
        print(f"Loaded features: {df.shape}")
    except:
        print("Features not found. Please run feature_engineering.py first.")
        return
    
    # Create dataset
    creator = DatasetCreator()
    validator = DatasetValidator()
    
    # Create training dataset with 3-hour prediction horizon
    df_dataset = creator.create_training_dataset(df)
    
    # Prepare features and target
    features, target, timestamps = creator.prepare_features_and_target(df_dataset)
    
    # Validate dataset
    validation_results = validator.validate_dataset(features, target, timestamps)
    
    # Save dataset splits
    output_dir = "/home/inamdar/kaggle/elias_aifbo/data_preparation/processed"
    dataset_info = creator.save_dataset_splits(features, target, timestamps, output_dir)
    
    # Save validation results
    validation_df = pd.DataFrame([validation_results])
    validation_df.to_csv(f"{output_dir}/dataset_validation.csv", index=False)
    
    print("\n=== Dataset Creation Complete ===")
    print(f"Ready for XGBoost training with {dataset_info['n_features']} features")


if __name__ == "__main__":
    main()