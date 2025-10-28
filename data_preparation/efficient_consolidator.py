"""
Efficient Data Consolidator
Memory-efficient consolidation focusing on physics-relevant sensors
"""

import pandas as pd
import numpy as np
import os
from glob import glob
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class EfficientDataConsolidator:
    """Memory-efficient data consolidation for physics-relevant sensors only"""
    
    def __init__(self, data_root):
        self.data_root = data_root
        
        # Priority sensors based on our physics analysis
        self.priority_sensors = [
            # Target and core temperature sensors
            'B205WC000.AM02',  # Target - chilled water return temp
            'B205WC000.AM01',  # Chilled water supply temp
            
            # Building B205 HVAC sensors
            'B205RC001.AM22',  # Return air temperature
            'B205RC001.AM21',  # Supply air temperature
            'B205RC001.AM23',  # Air flow rate
            'B205RC001.AM24',  # Air pressure
            'B205RC001.AO01',  # Damper control
            
            # Water system sensors
            'B205WC000.AM03',  # Water flow rate
            'B205WC000.AM04',  # Water pressure  
            'B205WC000.AO01',  # Pump control
            'B205WC000.AO02',  # Valve control
            
            # Weather station sensors (Building B106)
            'B106WS001.AM01',  # Outside air temperature
            'B106WS001.AM02',  # Humidity
            'B106WS001.AM03',  # Solar radiation
        ]
        
        # Expand to include similar sensor patterns
        self.sensor_patterns = [
            'B205WC0',   # Water cooling systems
            'B205RC0',   # Return/supply air
            'B205HW0',   # Hot water systems  
            'B106WS0',   # Weather station
            'B201',      # Building B201 sensors
        ]
        
    def find_relevant_sensors(self, building_files):
        """Find sensors matching our priority list and patterns"""
        
        relevant_files = []
        
        for file_path in building_files:
            sensor_name = os.path.basename(file_path).replace('.parquet', '')
            
            # Check priority sensors first
            if sensor_name in self.priority_sensors:
                relevant_files.append((file_path, sensor_name, 'priority'))
                continue
            
            # Check sensor patterns
            for pattern in self.sensor_patterns:
                if sensor_name.startswith(pattern):
                    relevant_files.append((file_path, sensor_name, 'pattern'))
                    break
        
        return relevant_files
    
    def consolidate_month_efficiently(self, month_dir, max_sensors=50):
        """Efficiently consolidate month data with sensor limits"""
        
        print(f"Processing {month_dir}...")
        
        # Find all parquet files
        all_files = []
        for building in ['B106', 'B201', 'B205']:
            building_path = os.path.join(self.data_root, month_dir, 'RBHU', building)
            if os.path.exists(building_path):
                building_files = glob(os.path.join(building_path, '*.parquet'))
                all_files.extend(building_files)
        
        if not all_files:
            print(f"  No files found in {month_dir}")
            return None
        
        # Find relevant sensors
        relevant_files = self.find_relevant_sensors(all_files)
        
        # Prioritize and limit sensors
        priority_files = [(f, s, t) for f, s, t in relevant_files if t == 'priority']
        pattern_files = [(f, s, t) for f, s, t in relevant_files if t == 'pattern']
        
        # Take priority sensors first, then fill with pattern sensors
        selected_files = priority_files[:max_sensors]
        remaining_slots = max_sensors - len(selected_files)
        
        if remaining_slots > 0:
            selected_files.extend(pattern_files[:remaining_slots])
        
        print(f"  Processing {len(selected_files)} sensors (from {len(all_files)} total)")
        
        # Load sensor data efficiently
        sensor_data = {}
        common_timestamps = None
        
        for file_path, sensor_name, _ in selected_files:
            try:
                # Load sensor data
                df = pd.read_parquet(file_path)
                
                if len(df) > 0 and 'time' in df.columns and 'data' in df.columns:
                    # Convert timezone-aware datetime to timezone-naive
                    df['time'] = pd.to_datetime(df['time']).dt.tz_localize(None)
                    
                    # Resample to 10-minute intervals to standardize
                    df = df.set_index('time')
                    df = df.resample('10T').mean()  # 10-minute average
                    
                    sensor_data[sensor_name] = df['data']
                    
                    # Keep track of timestamps
                    if common_timestamps is None:
                        common_timestamps = df.index
                        
            except Exception as e:
                print(f"    Error loading {sensor_name}: {e}")
                continue
        
        if not sensor_data:
            print(f"  No valid sensor data in {month_dir}")
            return None
        
        # Combine sensors with outer join to handle different time ranges
        combined_df = pd.DataFrame(sensor_data)
        
        # Reset index and rename
        combined_df = combined_df.reset_index()
        combined_df = combined_df.rename(columns={'time': 'timestamp'})
        
        # Sort by timestamp
        combined_df = combined_df.sort_values('timestamp')
        
        print(f"  Consolidated: {len(combined_df):,} rows, {len(combined_df.columns)-1:,} sensors")
        
        return combined_df
    
    def create_efficient_training_data(self, train_months):
        """Create training dataset efficiently"""
        
        print("Creating efficient training dataset...")
        
        # Process each month and save separately to manage memory
        month_files = []
        temp_dir = "/home/inamdar/kaggle/elias_aifbo/data_preparation/temp"
        os.makedirs(temp_dir, exist_ok=True)
        
        for month in train_months:
            month_df = self.consolidate_month_efficiently(month)
            
            if month_df is not None:
                # Save month data temporarily
                month_file = os.path.join(temp_dir, f"{month}.parquet")
                month_df.to_parquet(month_file, index=False)
                month_files.append(month_file)
                print(f"  Saved {month} to temporary file")
        
        if not month_files:
            raise ValueError("No training data found")
        
        # Combine monthly files efficiently
        print("Combining monthly data...")
        combined_dfs = []
        
        for month_file in month_files:
            df = pd.read_parquet(month_file)
            combined_dfs.append(df)
        
        train_data = pd.concat(combined_dfs, ignore_index=True)
        train_data = train_data.sort_values('timestamp').reset_index(drop=True)
        
        # Clean up temporary files
        for month_file in month_files:
            os.remove(month_file)
        os.rmdir(temp_dir)
        
        print(f"Training data: {len(train_data):,} rows, {len(train_data.columns)-1:,} sensors")
        
        return train_data
    
    def save_efficient_data(self, output_dir):
        """Save consolidated data efficiently"""
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Training months
        train_months = ["RBHU-2025-01", "RBHU-2025-02", "RBHU-2025-03", "RBHU-2025-04", "RBHU-2025-05"]
        
        # Create training data
        train_data = self.create_efficient_training_data(train_months)
        
        # Ensure target sensor is present
        target_sensor = 'B205WC000.AM02'
        if target_sensor not in train_data.columns:
            print(f"WARNING: Target sensor {target_sensor} not found!")
            print("Available B205WC000 sensors:", [col for col in train_data.columns if 'B205WC000' in col])
        
        train_path = os.path.join(output_dir, 'train_consolidated.parquet')
        train_data.to_parquet(train_path, index=False)
        print(f"Saved training data to {train_path}")
        
        # Copy metadata
        metadata_source = os.path.join(self.data_root, 'metadata.parquet')
        metadata_dest = os.path.join(output_dir, 'metadata.parquet')
        
        if os.path.exists(metadata_source):
            metadata = pd.read_parquet(metadata_source)
            metadata.to_parquet(metadata_dest, index=False)
            print(f"Saved metadata to {metadata_dest}")
        
        # Print sensor summary
        sensors = [col for col in train_data.columns if col != 'timestamp']
        print(f"\nSensors included:")
        for sensor in sorted(sensors)[:20]:  # First 20
            print(f"  {sensor}")
        if len(sensors) > 20:
            print(f"  ... and {len(sensors)-20} more")
        
        return {
            'train_path': train_path,
            'metadata_path': metadata_dest if os.path.exists(metadata_source) else None,
            'train_shape': train_data.shape,
            'sensors_included': len(sensors),
            'target_sensor_present': target_sensor in train_data.columns
        }


def main():
    """Run efficient data consolidation"""
    
    # Data paths
    data_root = "/home/inamdar/kaggle/elias_aifbo/data/kaggle_dl/ai-based-modeling-for-energy-efficient-buildings"
    output_dir = "/home/inamdar/kaggle/elias_aifbo/data_preparation/consolidated"
    
    # Create efficient consolidator
    consolidator = EfficientDataConsolidator(data_root)
    
    # Consolidate and save data
    results = consolidator.save_efficient_data(output_dir)
    
    print("\n=== Efficient Data Consolidation Complete ===")
    for key, value in results.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()