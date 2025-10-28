#!/usr/bin/env python3
"""
ELIAS AI FBO Competition - Data Preparation for Training

This script shows exactly how to transform raw parquet files
into training data (X_train, y_train) for the competition.
"""

import pandas as pd
import numpy as np
import os
import glob
from pathlib import Path
from datetime import timedelta
import warnings
warnings.filterwarnings('ignore')

def load_training_data(base_path="data/kaggle_dl/ai-based-modeling-for-energy-efficient-buildings"):
    """
    STEP 1: Load all raw parquet files
    """
    print("🔄 STEP 1: Loading raw data files...")
    
    training_months = ['RBHU-2025-01', 'RBHU-2025-02', 'RBHU-2025-03', 
                      'RBHU-2025-04', 'RBHU-2025-05']
    
    # Load target variable
    target_data = []
    for month in training_months:
        target_path = f"{base_path}/{month}/RBHU/B205/B205WC000.AM02.parquet"
        if os.path.exists(target_path):
            df = pd.read_parquet(target_path)
            df['month'] = month
            target_data.append(df)
    
    target_df = pd.concat(target_data, ignore_index=True)
    target_df['time'] = pd.to_datetime(target_df['time'])
    
    # Load predictor sensors (sample approach)
    sensor_data = {}
    
    for month in training_months[:2]:  # Sample first 2 months for demo
        month_path = f"{base_path}/{month}/RBHU"
        
        # Find all sensor files except target
        sensor_files = glob.glob(f"{month_path}/**/*.parquet", recursive=True)
        
        for file_path in sensor_files[:50]:  # Sample first 50 sensors for demo
            if 'B205WC000.AM02' not in file_path:  # Skip target
                sensor_name = Path(file_path).stem  # Get filename without extension
                
                try:
                    df = pd.read_parquet(file_path)
                    df['time'] = pd.to_datetime(df['time'])
                    
                    # Use sensor name as key, append data if already exists
                    if sensor_name in sensor_data:
                        sensor_data[sensor_name] = pd.concat([sensor_data[sensor_name], df])
                    else:
                        sensor_data[sensor_name] = df
                        
                except Exception as e:
                    print(f"⚠️  Error loading {file_path}: {e}")
    
    print(f"✅ Loaded target data: {len(target_df):,} readings")
    print(f"✅ Loaded {len(sensor_data)} predictor sensors")
    
    return target_df, sensor_data

def create_aligned_dataset(target_df, sensor_data):
    """
    STEP 2: Align all sensors to common timestamps
    """
    print("\n🔄 STEP 2: Creating time-aligned dataset...")
    
    # Get time range
    all_times = set(target_df['time'])
    for df in sensor_data.values():
        all_times.update(df['time'])
    
    # Create regular time grid (15-minute intervals)
    start_time = min(all_times)
    end_time = max(all_times)
    time_grid = pd.date_range(start=start_time, end=end_time, freq='15T')
    
    print(f"📅 Time grid: {len(time_grid):,} timestamps from {start_time} to {end_time}")
    
    # Create feature matrix
    feature_matrix = pd.DataFrame(index=time_grid)
    
    # Align target variable
    target_aligned = target_df.set_index('time')['data'].reindex(time_grid)
    target_aligned = target_aligned.interpolate(method='linear').fillna(method='ffill').fillna(method='bfill')
    
    # Align all predictor sensors
    for sensor_name, df in sensor_data.items():
        try:
            sensor_series = df.set_index('time')['data'].reindex(time_grid)
            sensor_series = sensor_series.interpolate(method='linear').fillna(method='ffill').fillna(method='bfill')
            feature_matrix[sensor_name] = sensor_series
        except Exception as e:
            print(f"⚠️  Error aligning {sensor_name}: {e}")
    
    print(f"✅ Aligned dataset shape: {feature_matrix.shape}")
    
    return feature_matrix, target_aligned

def engineer_features(feature_matrix, target_series):
    """
    STEP 3: Create engineered features
    """
    print("\n🔄 STEP 3: Engineering features...")
    
    # Add time-based features
    time_features = pd.DataFrame(index=feature_matrix.index)
    time_features['hour'] = feature_matrix.index.hour
    time_features['day_of_week'] = feature_matrix.index.dayofweek
    time_features['month'] = feature_matrix.index.month
    time_features['is_weekend'] = (feature_matrix.index.dayofweek >= 5).astype(int)
    time_features['is_business_hours'] = ((feature_matrix.index.hour >= 8) & 
                                        (feature_matrix.index.hour <= 18)).astype(int)
    
    # Combine features
    all_features = pd.concat([feature_matrix, time_features], axis=1)
    
    print(f"✅ Features with time: {all_features.shape}")
    
    # Create lagged features (sample - just 3h lag for demo)
    lagged_features = pd.DataFrame(index=all_features.index)
    
    for col in feature_matrix.columns[:10]:  # Sample first 10 sensors for demo
        # 3-hour lag
        lagged_features[f"{col}_lag3h"] = all_features[col].shift(12)  # 12 * 15min = 3h
        # 6-hour lag  
        lagged_features[f"{col}_lag6h"] = all_features[col].shift(24)  # 24 * 15min = 6h
    
    # Combine all features
    final_features = pd.concat([all_features, lagged_features], axis=1)
    
    print(f"✅ Final features shape: {final_features.shape}")
    
    return final_features, target_series

def apply_lead_time_constraint(X, y, lead_hours=3):
    """
    STEP 4: Apply 3-hour lead time constraint
    """
    print(f"\n🔄 STEP 4: Applying {lead_hours}-hour lead time constraint...")
    
    # Calculate shift in time periods (15-min intervals)
    shift_periods = lead_hours * 4  # 4 periods per hour
    
    # Shift features back by lead time
    # Features at time t should predict target at time t + lead_hours
    X_shifted = X.shift(shift_periods)
    
    # Find valid indices (where both X and y have data)
    valid_idx = X_shifted.dropna().index.intersection(y.dropna().index)
    
    X_final = X_shifted.loc[valid_idx]
    y_final = y.loc[valid_idx]
    
    print(f"✅ Constraint applied: {X_final.shape} samples valid")
    print(f"   Features from: {X_final.index.min()} to {X_final.index.max()}")
    print(f"   Targets from: {y_final.index.min()} to {y_final.index.max()}")
    
    return X_final, y_final

def split_train_validation(X, y):
    """
    STEP 5: Split into train/validation sets
    """
    print("\n🔄 STEP 5: Splitting train/validation...")
    
    # Time-based split (not random)
    split_date = pd.Timestamp('2025-04-01')
    
    train_mask = X.index < split_date
    val_mask = X.index >= split_date
    
    X_train = X[train_mask]
    X_val = X[val_mask]
    y_train = y[train_mask]
    y_val = y[val_mask]
    
    print(f"✅ Train set: {X_train.shape}")
    print(f"✅ Validation set: {X_val.shape}")
    
    return X_train, X_val, y_train, y_val

def prepare_training_data():
    """
    Complete data preparation pipeline
    """
    print("🏗️ COMPLETE DATA PREPARATION PIPELINE")
    print("="*80)
    
    # Execute all steps
    target_df, sensor_data = load_training_data()
    feature_matrix, target_series = create_aligned_dataset(target_df, sensor_data)
    X_engineered, y_target = engineer_features(feature_matrix, target_series)
    X_constrained, y_constrained = apply_lead_time_constraint(X_engineered, y_target, lead_hours=3)
    X_train, X_val, y_train, y_val = split_train_validation(X_constrained, y_constrained)
    
    print("\n✅ DATA PREPARATION COMPLETE!")
    print("="*60)
    print(f"📈 Training features: {X_train.shape}")
    print(f"🎯 Training targets: {y_train.shape}")
    print(f"📊 Validation features: {X_val.shape}")
    print(f"🎯 Validation targets: {y_val.shape}")
    
    return X_train, X_val, y_train, y_val

def demo_training():
    """
    Demonstrate how to use the prepared data for training
    """
    print("\n\n🤖 TRAINING DEMONSTRATION")
    print("="*60)
    
    # Prepare data
    X_train, X_val, y_train, y_val = prepare_training_data()
    
    # Train a simple model
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error
    
    print("🔧 Training RandomForestRegressor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    
    # Handle NaN values
    X_train_clean = X_train.fillna(X_train.median())
    X_val_clean = X_val.fillna(X_train.median())  # Use train median for val
    
    # Train model
    model.fit(X_train_clean, y_train)
    
    # Validate
    val_pred = model.predict(X_val_clean)
    mse = mean_squared_error(y_val, val_pred)
    
    print(f"✅ Model trained successfully!")
    print(f"📊 Validation MSE: {mse:.4f}")
    print(f"📈 Model can predict cooling demand 3 hours ahead!")
    
    return model, mse

if __name__ == "__main__":
    # Run the complete pipeline
    try:
        demo_training()
    except Exception as e:
        print(f"❌ Error in pipeline: {e}")
        print("\n💡 This is a demonstration script.")
        print("   Actual implementation may need adjustments based on your system.")