"""
Data Consolidation Script
Consolidates monthly sensor data into unified training and test datasets
"""

import pandas as pd
import numpy as np
import os
from glob import glob
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class DataConsolidator:
    """Consolidates sensor data from monthly directories"""
    
    def __init__(self, data_root):
        self.data_root = data_root
        
    def consolidate_month_data(self, month_dir):
        """Consolidate all sensors for a given month"""
        
        print(f"Processing {month_dir}...")
        
        # Find all parquet files in the month
        parquet_files = []
        
        # Search in building directories
        for building in ['B106', 'B201', 'B205']:
            building_path = os.path.join(self.data_root, month_dir, 'RBHU', building)
            if os.path.exists(building_path):
                building_files = glob(os.path.join(building_path, '*.parquet'))
                parquet_files.extend(building_files)
        
        if not parquet_files:
            print(f"  No parquet files found in {month_dir}")
            return None
        
        print(f"  Found {len(parquet_files)} sensor files")
        
        # Load and combine all sensors
        sensor_data = {}
        timestamps = None
        
        for file_path in parquet_files:
            try:
                # Extract sensor name from file path
                sensor_name = os.path.basename(file_path).replace('.parquet', '')
                
                # Load sensor data
                df = pd.read_parquet(file_path)
                
                if len(df) > 0 and 'time' in df.columns:
                    # Store sensor values (columns are 'time' and 'data')
                    if 'data' in df.columns:
                        # Convert timezone-aware datetime to timezone-naive
                        df['time'] = pd.to_datetime(df['time']).dt.tz_localize(None)
                        sensor_data[sensor_name] = df.set_index('time')['data']
                    
                    # Keep timestamps for reference
                    if timestamps is None:
                        timestamps = df['time']
                        
            except Exception as e:
                print(f"    Error loading {sensor_name}: {e}")
                continue
        
        if not sensor_data:
            print(f"  No valid sensor data in {month_dir}")
            return None
        
        # Combine all sensors into single DataFrame
        combined_df = pd.DataFrame(sensor_data)
        
        # Reset index to have timestamp as column
        combined_df = combined_df.reset_index()
        combined_df = combined_df.rename(columns={'time': 'timestamp'})
        
        # Sort by timestamp
        combined_df = combined_df.sort_values('timestamp')
        
        print(f"  Consolidated: {len(combined_df):,} rows, {len(combined_df.columns)-1:,} sensors")
        
        return combined_df
    
    def create_training_data(self, train_months):
        """Create consolidated training dataset"""
        
        print("Creating training dataset...")
        
        train_dfs = []
        
        for month in train_months:
            month_df = self.consolidate_month_data(month)
            if month_df is not None:
                train_dfs.append(month_df)
        
        if not train_dfs:
            raise ValueError("No training data found")
        
        # Combine all months
        train_data = pd.concat(train_dfs, ignore_index=True)
        train_data = train_data.sort_values('timestamp').reset_index(drop=True)
        
        print(f"Training data: {len(train_data):,} rows, {len(train_data.columns)-1:,} sensors")
        
        return train_data
    
    def create_test_data(self, test_months):
        """Create consolidated test dataset"""
        
        print("Creating test dataset...")
        
        test_dfs = []
        
        for month in test_months:
            month_df = self.consolidate_month_data(month)
            if month_df is not None:
                test_dfs.append(month_df)
        
        if not test_dfs:
            print("No test data found")
            return None
        
        # Combine all months
        test_data = pd.concat(test_dfs, ignore_index=True)
        test_data = test_data.sort_values('timestamp').reset_index(drop=True)
        
        print(f"Test data: {len(test_data):,} rows, {len(test_data.columns)-1:,} sensors")
        
        return test_data
    
    def save_consolidated_data(self, output_dir):
        """Save consolidated training and test data"""
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Training months
        train_months = ["RBHU-2025-01", "RBHU-2025-02", "RBHU-2025-03", "RBHU-2025-04", "RBHU-2025-05"]
        
        # Test months  
        test_months = ["RBHU-2025-06", "RBHU-2025-07"]
        
        # Create training data
        train_data = self.create_training_data(train_months)
        train_path = os.path.join(output_dir, 'train_consolidated.parquet')
        train_data.to_parquet(train_path, index=False)
        print(f"Saved training data to {train_path}")
        
        # Create test data
        test_data = self.create_test_data(test_months)
        if test_data is not None:
            test_path = os.path.join(output_dir, 'test_consolidated.parquet')
            test_data.to_parquet(test_path, index=False)
            print(f"Saved test data to {test_path}")
        
        # Copy metadata
        metadata_source = os.path.join(self.data_root, 'metadata.parquet')
        metadata_dest = os.path.join(output_dir, 'metadata.parquet')
        
        if os.path.exists(metadata_source):
            metadata = pd.read_parquet(metadata_source)
            metadata.to_parquet(metadata_dest, index=False)
            print(f"Saved metadata to {metadata_dest}")
        
        return {
            'train_path': train_path,
            'test_path': test_path if test_data is not None else None,
            'metadata_path': metadata_dest if os.path.exists(metadata_source) else None,
            'train_shape': train_data.shape,
            'test_shape': test_data.shape if test_data is not None else None
        }


def main():
    """Consolidate data for pipeline"""
    
    # Data paths
    data_root = "/home/inamdar/kaggle/elias_aifbo/data/kaggle_dl/ai-based-modeling-for-energy-efficient-buildings"
    output_dir = "/home/inamdar/kaggle/elias_aifbo/data_preparation/consolidated"
    
    # Create consolidator
    consolidator = DataConsolidator(data_root)
    
    # Consolidate and save data
    results = consolidator.save_consolidated_data(output_dir)
    
    print("\n=== Data Consolidation Complete ===")
    for key, value in results.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()