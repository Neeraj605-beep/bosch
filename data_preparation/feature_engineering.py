"""
Physics-Based Feature Engineering Pipeline
Creates advanced features based on building physics and HVAC system dynamics
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from config import DataPrepConfig

class PhysicsFeatureEngineer:
    """Creates physics-based features for HVAC system modeling"""
    
    def __init__(self, config=None):
        self.config = config or DataPrepConfig()
        
    def create_all_features(self, df):
        """Create all physics-based features"""
        
        print("Creating physics-based features...")
        
        # Start with copy
        df_features = df.copy()
        
        # 1. Temperature differential features
        df_features = self._create_temperature_differentials(df_features)
        
        # 2. System efficiency features
        df_features = self._create_efficiency_features(df_features)
        
        # 3. Thermal dynamics features
        df_features = self._create_thermal_dynamics(df_features)
        
        # 4. Control system features
        df_features = self._create_control_features(df_features)
        
        # 5. Weather interaction features
        df_features = self._create_weather_features(df_features)
        
        # 6. Time-based features
        df_features = self._create_time_features(df_features)
        
        print(f"Feature engineering complete: {len(df.columns)} -> {len(df_features.columns)} columns")
        
        return df_features
    
    def _create_temperature_differentials(self, df):
        """Create temperature differential features (strongest signal from analysis)"""
        
        print("Creating temperature differential features...")
        
        for temp_pair in self.config.TEMPERATURE_DELTA_FEATURES:
            temp1, temp2 = temp_pair
            
            if temp1 in df.columns and temp2 in df.columns:
                # Temperature difference
                diff_name = f"temp_diff_{temp1.replace('.', '_')}_minus_{temp2.replace('.', '_')}"
                df[diff_name] = df[temp1] - df[temp2]
                
                # Absolute temperature difference
                abs_diff_name = f"temp_abs_diff_{temp1.replace('.', '_')}_minus_{temp2.replace('.', '_')}"
                df[abs_diff_name] = np.abs(df[temp1] - df[temp2])
                
                # Temperature ratio
                ratio_name = f"temp_ratio_{temp1.replace('.', '_')}_over_{temp2.replace('.', '_')}"
                df[ratio_name] = np.where(df[temp2] != 0, df[temp1] / df[temp2], np.nan)
        
        return df
    
    def _create_efficiency_features(self, df):
        """Create system efficiency features"""
        
        print("Creating efficiency features...")
        
        # Chilled water system efficiency (key from analysis)
        if 'B205WC000.AM02' in df.columns and 'B205WC000.AM01' in df.columns and 'B205WC000.AM03' in df.columns:
            
            # Temperature rise across chiller
            df['chiller_temp_rise'] = df['B205WC000.AM02'] - df['B205WC000.AM01']
            
            # Cooling capacity proxy (temp difference * flow)
            df['cooling_capacity_proxy'] = df['chiller_temp_rise'] * df['B205WC000.AM03']
            
            # System efficiency (cooling per unit flow)
            df['system_efficiency'] = np.where(
                df['B205WC000.AM03'] > 0, 
                df['chiller_temp_rise'] / df['B205WC000.AM03'], 
                np.nan
            )
        
        # Air system efficiency
        if 'B205RC001.AM22' in df.columns and 'B205RC001.AM21' in df.columns and 'B205RC001.AM23' in df.columns:
            
            # Air temperature rise
            df['air_temp_rise'] = df['B205RC001.AM22'] - df['B205RC001.AM21']
            
            # Air system efficiency
            df['air_system_efficiency'] = np.where(
                df['B205RC001.AM23'] > 0, 
                df['air_temp_rise'] / df['B205RC001.AM23'], 
                np.nan
            )
        
        return df
    
    def _create_thermal_dynamics(self, df):
        """Create thermal dynamics features"""
        
        print("Creating thermal dynamics features...")
        
        # Temperature rates of change
        for sensor in ['B205WC000.AM02', 'B205WC000.AM01', 'B205RC001.AM22', 'B205RC001.AM21']:
            if sensor in df.columns:
                # Rate of change (derivative)
                rate_name = f"{sensor.replace('.', '_')}_rate"
                df[rate_name] = df[sensor].diff() / 10  # per minute (10-min intervals)
                
                # Acceleration (second derivative)
                accel_name = f"{sensor.replace('.', '_')}_acceleration"
                df[accel_name] = df[rate_name].diff() / 10 if rate_name in df.columns else np.nan
        
        # System response characteristics
        if 'B205WC000.AM02' in df.columns:
            # Temperature momentum (trend strength)
            df['target_momentum'] = df['B205WC000.AM02'].rolling(window=6, min_periods=3).apply(
                lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) >= 2 else 0
            )
            
            # Temperature volatility
            df['target_volatility'] = df['B205WC000.AM02'].rolling(window=6, min_periods=3).std()
        
        return df
    
    def _create_control_features(self, df):
        """Create control system features"""
        
        print("Creating control features...")
        
        # Control system status
        control_sensors = ['B205WC000.AO01', 'B205WC000.AO02', 'B205RC001.AO01']
        
        for sensor in control_sensors:
            if sensor in df.columns:
                # Control signal change
                change_name = f"{sensor.replace('.', '_')}_change"
                df[change_name] = df[sensor].diff()
                
                # Control activity (absolute change)
                activity_name = f"{sensor.replace('.', '_')}_activity"
                df[activity_name] = np.abs(df[sensor].diff())
        
        # System coordination (multiple controls moving together)
        if all(sensor in df.columns for sensor in ['B205WC000.AO01', 'B205WC000.AO02']):
            df['pump_valve_coordination'] = (
                df['B205WC000.AO01'].diff() * df['B205WC000.AO02'].diff()
            )
        
        return df
    
    def _create_weather_features(self, df):
        """Create weather interaction features"""
        
        print("Creating weather interaction features...")
        
        # Weather sensors
        if 'B106WS001.AM01' in df.columns:  # Outside air temperature
            
            # Temperature load (difference from comfort zone)
            comfort_temp = 22.0  # Typical comfort temperature
            df['outdoor_temp_load'] = np.abs(df['B106WS001.AM01'] - comfort_temp)
            
            # Cooling demand proxy
            if 'B205RC001.AM22' in df.columns:  # Indoor temperature
                df['cooling_demand'] = np.maximum(0, df['B205RC001.AM22'] - comfort_temp)
                df['indoor_outdoor_gradient'] = df['B205RC001.AM22'] - df['B106WS001.AM01']
        
        # Solar load effects
        if 'B106WS001.AM03' in df.columns:  # Solar radiation
            df['solar_load'] = df['B106WS001.AM03']
            
            # Combined weather load
            if 'outdoor_temp_load' in df.columns:
                df['total_weather_load'] = df['outdoor_temp_load'] + df['B106WS001.AM03'] * 0.1
        
        return df
    
    def _create_time_features(self, df):
        """Create time-based features"""
        
        print("Creating time-based features...")
        
        if 'timestamp' not in df.columns:
            return df
        
        # Basic time features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['day_of_year'] = df['timestamp'].dt.dayofyear
        
        # Business/operational features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_business_hours'] = ((df['hour'] >= 8) & (df['hour'] <= 18)).astype(int)
        df['is_peak_cooling'] = ((df['hour'] >= 12) & (df['hour'] <= 16)).astype(int)
        
        # Cyclical encoding for continuous time features
        for feature, period in [('hour', 24), ('day_of_week', 7), ('month', 12)]:
            df[f'{feature}_sin'] = np.sin(2 * np.pi * df[feature] / period)
            df[f'{feature}_cos'] = np.cos(2 * np.pi * df[feature] / period)
        
        return df
    
    def create_lag_features(self, df, target_col=None):
        """Create lag features for time series"""
        
        print("Creating lag features...")
        
        target_col = target_col or self.config.TARGET_COLUMN
        
        if target_col not in df.columns:
            print(f"Warning: Target column {target_col} not found for lag features")
            return df
        
        # Create lag features
        for lag in self.config.LAG_FEATURES:
            lag_name = f"{target_col.replace('.', '_')}_lag_{lag}min"
            df[lag_name] = df[target_col].shift(lag // 10)  # Convert to 10-min periods
        
        # Create rolling statistics
        for window in self.config.ROLLING_WINDOWS:
            window_periods = window // 10  # Convert to 10-min periods
            
            # Rolling mean
            df[f"{target_col.replace('.', '_')}_rolling_mean_{window}min"] = (
                df[target_col].rolling(window=window_periods, min_periods=1).mean()
            )
            
            # Rolling std
            df[f"{target_col.replace('.', '_')}_rolling_std_{window}min"] = (
                df[target_col].rolling(window=window_periods, min_periods=1).std()
            )
            
            # Rolling trend
            df[f"{target_col.replace('.', '_')}_rolling_trend_{window}min"] = (
                df[target_col].rolling(window=window_periods, min_periods=2).apply(
                    lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) >= 2 else 0
                )
            )
        
        return df


def main():
    """Test physics feature engineering"""
    
    # Load processed data
    processed_path = "/home/inamdar/kaggle/elias_aifbo/data_preparation/processed/train_cleaned.parquet"
    
    try:
        df = pd.read_parquet(processed_path)
        print(f"Loaded processed data: {df.shape}")
    except:
        print("Processed data not found. Please run data_loader.py first.")
        return
    
    # Create features
    engineer = PhysicsFeatureEngineer()
    
    # Create physics features
    df_features = engineer.create_all_features(df)
    
    # Create lag features
    df_features = engineer.create_lag_features(df_features)
    
    # Save features
    output_path = "/home/inamdar/kaggle/elias_aifbo/data_preparation/features/train_physics_features.parquet"
    df_features.to_parquet(output_path, index=False)
    
    print(f"Saved physics features to {output_path}")
    print(f"Final feature count: {len(df_features.columns)}")
    
    # Show feature summary
    print("\nFeature categories:")
    feature_cols = [col for col in df_features.columns if col != 'timestamp']
    physics_features = [col for col in feature_cols if any(
        keyword in col.lower() 
        for keyword in ['temp_diff', 'efficiency', 'rate', 'momentum', 'control', 'weather', 'lag', 'rolling']
    )]
    
    print(f"Physics features created: {len(physics_features)}")
    print("Sample features:", physics_features[:10])


if __name__ == "__main__":
    main()