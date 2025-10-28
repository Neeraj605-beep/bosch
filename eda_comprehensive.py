#!/usr/bin/env python3
"""
ELIAS AI Building Load Prediction - Comprehensive Exploratory Data Analysis
==========================================================================

Comprehensive EDA script for the Energy-Efficient Buildings dataset.
Performs data quality checks, sensor behavior analysis, and visualization
before model training for cooling load prediction competition.

Dataset: RBHU Campus Building Sensor Data (2025 Jan-May training period)
Target Variable: B205WC000.AM02 (chilled-water return temperature)
Sampling Interval: ~10 minutes
Competition Goal: Predict cooling load 3 hours in advance

Author: Data Science Team
Date: October 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from datetime import datetime, timedelta
from collections import defaultdict
import json
from scipy import stats
import os
from typing import Dict, List, Tuple, Optional

# Configuration
warnings.filterwarnings('ignore')
plt.style.use('default')
sns.set_palette("husl")

# Global settings
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Data paths
BASE_DIR = Path("/home/inamdar/kaggle/elias_aifbo")
DATA_DIR = BASE_DIR / "data" / "kaggle_dl" / "ai-based-modeling-for-energy-efficient-buildings"
REPORTS_DIR = BASE_DIR / "reports" / "eda_plots"
OUTPUT_DIR = BASE_DIR / "outputs" / "eda_analysis"

# Target variable and sampling configuration
TARGET_VARIABLE = "B205WC000.AM02"
EXPECTED_SAMPLING_MINUTES = 10
TRAINING_MONTHS = ['01', '02', '03', '04', '05']
HISTORICAL_MONTHS = ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12']

class BuildingDataEDA:
    """Comprehensive EDA class for building sensor data analysis"""
    
    def __init__(self):
        """Initialize EDA analyzer with configuration"""
        self.data_dir = DATA_DIR
        self.reports_dir = REPORTS_DIR
        self.output_dir = OUTPUT_DIR
        
        # Create output directories
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize analysis results storage
        self.analysis_results = {}
        self.combined_data = None
        self.target_data = None
        self.file_inventory = []
        
        print("🏢 ELIAS AI Building Load Prediction - Comprehensive EDA")
        print("=" * 70)
        print(f"📊 Target Variable: {TARGET_VARIABLE}")
        print(f"📅 Analysis Period: 2025 Jan-May (Training Data)")
        print(f"⏱️  Expected Sampling: {EXPECTED_SAMPLING_MINUTES} minutes")
        print(f"📁 Data Directory: {self.data_dir}")
        print(f"📈 Reports Directory: {self.reports_dir}")
        print("")

    def discover_files(self) -> Dict[str, List[Path]]:
        """Discover all parquet files in monthly subdirectories"""
        print("🔍 1. DATA FILE DISCOVERY")
        print("-" * 50)
        
        file_inventory = defaultdict(list)
        total_files = 0
        
        # Search training months (2025-01 to 2025-05)
        for month in TRAINING_MONTHS:
            month_dir = self.data_dir / f"RBHU-2025-{month}"
            if month_dir.exists():
                parquet_files = list(month_dir.glob("**/*.parquet"))
                file_inventory[f"2025-{month}"] = parquet_files
                total_files += len(parquet_files)
                print(f"📁 2025-{month}: {len(parquet_files):,} files")
            else:
                print(f"❌ 2025-{month}: Directory not found")
        
        # Search for 2024 historical data (optional)
        historical_files = 0
        for month in HISTORICAL_MONTHS:
            month_dir_1 = self.data_dir.parent / "12590466" / f"RBHU-2024-{month}"
            month_dir_2 = self.data_dir.parent / "14591934" / f"RBHU-2024-{month}"
            
            for month_dir in [month_dir_1, month_dir_2]:
                if month_dir.exists():
                    parquet_files = list(month_dir.glob("**/*.parquet"))
                    if parquet_files:
                        file_inventory[f"2024-{month}"] = parquet_files
                        historical_files += len(parquet_files)
        
        print(f"📊 Total Training Files (2025): {total_files:,}")
        print(f"📊 Total Historical Files (2024): {historical_files:,}")
        
        self.file_inventory = file_inventory
        return file_inventory

    def load_target_variable_data(self) -> pd.DataFrame:
        """Load target variable data across all training months"""
        print(f"\n🎯 2. TARGET VARIABLE DATA LOADING")
        print("-" * 50)
        
        target_data_list = []
        months_with_target = []
        
        for month in TRAINING_MONTHS:
            month_key = f"2025-{month}"
            if month_key in self.file_inventory:
                # Look for target variable file
                target_files = [f for f in self.file_inventory[month_key] 
                              if TARGET_VARIABLE in str(f)]
                
                if target_files:
                    target_file = target_files[0]  # Take first match
                    try:
                        df = pd.read_parquet(target_file)
                        df['time'] = pd.to_datetime(df['time'])
                        df['month'] = month
                        df['file_source'] = str(target_file)
                        target_data_list.append(df)
                        months_with_target.append(month)
                        print(f"✅ {month}: {len(df):,} records from {target_file.name}")
                    except Exception as e:
                        print(f"❌ {month}: Error loading {target_file.name}: {e}")
                else:
                    print(f"⚠️  {month}: Target variable file not found")
        
        if target_data_list:
            combined_target = pd.concat(target_data_list, ignore_index=True)
            combined_target = combined_target.sort_values('time').reset_index(drop=True)
            
            print(f"\n📊 Target Variable Summary:")
            print(f"   Months loaded: {len(months_with_target)}/5")
            print(f"   Total records: {len(combined_target):,}")
            print(f"   Date range: {combined_target['time'].min()} to {combined_target['time'].max()}")
            print(f"   Duration: {(combined_target['time'].max() - combined_target['time'].min()).days} days")
            
            self.target_data = combined_target
            return combined_target
        else:
            print("❌ No target variable data loaded!")
            return pd.DataFrame()

    def load_sample_sensor_data(self, sample_size: int = 100) -> pd.DataFrame:
        """Load a representative sample of sensor data for analysis"""
        print(f"\n📊 3. SAMPLE SENSOR DATA LOADING")
        print("-" * 50)
        
        # Collect representative files from each month and building
        sample_files = []
        
        for month in TRAINING_MONTHS:
            month_key = f"2025-{month}"
            if month_key in self.file_inventory:
                month_files = self.file_inventory[month_key]
                
                # Stratify by building and sensor type
                building_files = defaultdict(list)
                for file_path in month_files:
                    parts = file_path.stem.split('.')
                    if len(parts) >= 2:
                        building = parts[0][:4]  # B106, B201, B205
                        sensor_type = parts[0][4:6]  # AH, FC, WC, etc.
                        category = f"{building}_{sensor_type}"
                        building_files[category].append(file_path)
                
                # Sample from each category
                month_sample = []
                files_per_month = min(20, sample_size // len(TRAINING_MONTHS))
                categories = list(building_files.keys())
                files_per_category = max(1, files_per_month // len(categories))
                
                for category, files in building_files.items():
                    if files:
                        sample_count = min(files_per_category, len(files))
                        category_sample = np.random.choice(files, sample_count, replace=False)
                        month_sample.extend(category_sample)
                
                sample_files.extend(month_sample[:files_per_month])
        
        # Limit total sample size
        if len(sample_files) > sample_size:
            sample_files = np.random.choice(sample_files, sample_size, replace=False)
        
        print(f"📁 Loading {len(sample_files)} representative sensor files...")
        
        # Load sample data
        sample_data_list = []
        successful_loads = 0
        
        for i, file_path in enumerate(sample_files):
            if i % 20 == 0:
                print(f"   Loading batch {i//20 + 1}/{(len(sample_files)-1)//20 + 1}...")
            
            try:
                df = pd.read_parquet(file_path)
                df['time'] = pd.to_datetime(df['time'])
                df['sensor_id'] = file_path.stem
                df['building'] = file_path.stem[:4]
                df['sensor_type'] = file_path.stem[4:6]
                df['file_source'] = str(file_path)
                sample_data_list.append(df)
                successful_loads += 1
            except Exception as e:
                print(f"⚠️  Error loading {file_path.name}: {e}")
        
        if sample_data_list:
            combined_sample = pd.concat(sample_data_list, ignore_index=True)
            combined_sample = combined_sample.sort_values('time').reset_index(drop=True)
            
            print(f"\n📊 Sample Data Summary:")
            print(f"   Files loaded: {successful_loads}/{len(sample_files)}")
            print(f"   Total records: {len(combined_sample):,}")
            print(f"   Unique sensors: {combined_sample['sensor_id'].nunique()}")
            print(f"   Buildings: {sorted(combined_sample['building'].unique())}")
            print(f"   Sensor types: {sorted(combined_sample['sensor_type'].unique())}")
            
            self.combined_data = combined_sample
            return combined_sample
        else:
            print("❌ No sample data loaded!")
            return pd.DataFrame()

    def run_data_integrity_checks(self):
        """Comprehensive data integrity and quality checks"""
        print(f"\n🔍 4. DATA INTEGRITY AND QUALITY CHECKS")
        print("-" * 50)
        
        integrity_results = {}
        
        # Target variable checks
        if self.target_data is not None and not self.target_data.empty:
            target_checks = self.analyze_time_series_integrity(
                self.target_data, "Target Variable"
            )
            integrity_results['target_variable'] = target_checks
        
        # Sample data checks
        if self.combined_data is not None and not self.combined_data.empty:
            sample_checks = self.analyze_time_series_integrity(
                self.combined_data, "Sample Sensor Data"
            )
            integrity_results['sample_data'] = sample_checks
        
        self.analysis_results['data_integrity'] = integrity_results
        return integrity_results

    def analyze_time_series_integrity(self, data: pd.DataFrame, data_name: str) -> Dict:
        """Analyze time series data integrity"""
        print(f"\n📊 {data_name} Integrity Analysis:")
        
        results = {
            'total_records': len(data),
            'time_span': {},
            'missing_timestamps': 0,
            'duplicate_timestamps': 0,
            'constant_columns': [],
            'missing_data_summary': {},
            'sampling_frequency': {}
        }
        
        if 'time' in data.columns:
            # Time span analysis
            time_min = data['time'].min()
            time_max = data['time'].max()
            duration_days = (time_max - time_min).days
            
            results['time_span'] = {
                'start': time_min.isoformat(),
                'end': time_max.isoformat(),
                'duration_days': duration_days,
                'total_hours': duration_days * 24
            }
            
            print(f"   📅 Time span: {time_min} to {time_max} ({duration_days} days)")
            
            # Duplicate timestamp analysis
            duplicates = data['time'].duplicated().sum()
            results['duplicate_timestamps'] = duplicates
            if duplicates > 0:
                print(f"   ⚠️  Duplicate timestamps: {duplicates:,} ({duplicates/len(data)*100:.1f}%)")
            else:
                print(f"   ✅ No duplicate timestamps")
            
            # Sampling frequency analysis
            time_diffs = data['time'].sort_values().diff().dropna()
            if len(time_diffs) > 0:
                median_interval = time_diffs.median().total_seconds() / 60
                results['sampling_frequency'] = {
                    'median_minutes': median_interval,
                    'expected_minutes': EXPECTED_SAMPLING_MINUTES,
                    'frequency_consistent': abs(median_interval - EXPECTED_SAMPLING_MINUTES) < 2
                }
                print(f"   ⏱️  Median sampling interval: {median_interval:.1f} minutes")
                if abs(median_interval - EXPECTED_SAMPLING_MINUTES) < 2:
                    print(f"   ✅ Sampling frequency matches expected {EXPECTED_SAMPLING_MINUTES} minutes")
                else:
                    print(f"   ⚠️  Sampling frequency differs from expected {EXPECTED_SAMPLING_MINUTES} minutes")
        
        # Missing data analysis
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 0:
            missing_summary = {}
            for col in numeric_columns:
                missing_count = data[col].isnull().sum()
                missing_pct = (missing_count / len(data)) * 100
                missing_summary[col] = {
                    'count': missing_count,
                    'percentage': missing_pct
                }
                if missing_pct > 10:
                    print(f"   ⚠️  {col}: {missing_pct:.1f}% missing")
            
            results['missing_data_summary'] = missing_summary
            total_missing_pct = sum(info['percentage'] for info in missing_summary.values()) / len(missing_summary)
            print(f"   📊 Average missing data: {total_missing_pct:.1f}%")
        
        # Constant column detection
        constant_columns = []
        for col in numeric_columns:
            if data[col].nunique() <= 1:
                constant_columns.append(col)
        
        results['constant_columns'] = constant_columns
        if constant_columns:
            print(f"   ⚠️  Constant columns: {constant_columns}")
        else:
            print(f"   ✅ No constant columns detected")
        
        return results

    def create_target_variable_analysis(self):
        """Comprehensive target variable analysis and visualization"""
        print(f"\n🎯 5. TARGET VARIABLE ANALYSIS")
        print("-" * 50)
        
        if self.target_data is None or self.target_data.empty:
            print("❌ No target data available for analysis")
            return
        
        # Statistical summary
        data_col = 'data'  # Assuming 'data' column contains the sensor values
        if data_col not in self.target_data.columns:
            print(f"❌ Data column '{data_col}' not found in target data")
            return
        
        target_values = self.target_data[data_col].dropna()
        
        print(f"📊 Target Variable ({TARGET_VARIABLE}) Statistics:")
        print(f"   Records: {len(target_values):,}")
        print(f"   Mean: {target_values.mean():.2f}")
        print(f"   Std: {target_values.std():.2f}")
        print(f"   Min: {target_values.min():.2f}")
        print(f"   Max: {target_values.max():.2f}")
        print(f"   Range: {target_values.max() - target_values.min():.2f}")
        
        # Create visualizations
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Time series plot
        axes[0, 0].plot(self.target_data['time'], self.target_data[data_col], 
                       linewidth=0.5, alpha=0.7, color='blue')
        axes[0, 0].set_title(f'{TARGET_VARIABLE} - Time Series')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Temperature (°C)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Distribution plot
        axes[0, 1].hist(target_values, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 1].axvline(target_values.mean(), color='red', linestyle='--', label=f'Mean: {target_values.mean():.2f}')
        axes[0, 1].axvline(target_values.median(), color='green', linestyle='--', label=f'Median: {target_values.median():.2f}')
        axes[0, 1].set_title(f'{TARGET_VARIABLE} - Distribution')
        axes[0, 1].set_xlabel('Temperature (°C)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Daily pattern (average by hour)
        self.target_data['hour'] = self.target_data['time'].dt.hour
        hourly_avg = self.target_data.groupby('hour')[data_col].mean()
        axes[1, 0].plot(hourly_avg.index, hourly_avg.values, marker='o', linewidth=2, color='green')
        axes[1, 0].set_title(f'{TARGET_VARIABLE} - Daily Pattern')
        axes[1, 0].set_xlabel('Hour of Day')
        axes[1, 0].set_ylabel('Average Temperature (°C)')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_xticks(range(0, 24, 2))
        
        # Rolling statistics (daily and weekly)
        self.target_data = self.target_data.set_index('time').sort_index()
        daily_roll = self.target_data[data_col].rolling('1D').mean()
        weekly_roll = self.target_data[data_col].rolling('7D').mean()
        
        axes[1, 1].plot(daily_roll.index, daily_roll.values, label='Daily Rolling Mean', alpha=0.7)
        axes[1, 1].plot(weekly_roll.index, weekly_roll.values, label='Weekly Rolling Mean', linewidth=2)
        axes[1, 1].set_title(f'{TARGET_VARIABLE} - Rolling Statistics')
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].set_ylabel('Temperature (°C)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.reports_dir / 'target_variable_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Reset index
        self.target_data = self.target_data.reset_index()
        
        print(f"📈 Target analysis visualization saved to: {self.reports_dir / 'target_variable_analysis.png'}")

    def create_feature_correlation_analysis(self):
        """Feature correlation analysis with target variable"""
        print(f"\n🔗 6. FEATURE CORRELATION ANALYSIS")
        print("-" * 50)
        
        if self.combined_data is None or self.combined_data.empty:
            print("❌ No sample data available for correlation analysis")
            return
        
        # Prepare data for correlation analysis
        # Pivot data to have sensors as columns
        numeric_data = self.combined_data[['time', 'sensor_id', 'data']].copy()
        pivot_data = numeric_data.pivot_table(index='time', columns='sensor_id', values='data', aggfunc='mean')
        
        # Add target variable data if available
        if self.target_data is not None and not self.target_data.empty:
            target_pivot = self.target_data.set_index('time')['data'].rename(TARGET_VARIABLE)
            # Align time indices
            common_times = pivot_data.index.intersection(target_pivot.index)
            if len(common_times) > 0:
                pivot_data = pivot_data.loc[common_times]
                target_aligned = target_pivot.loc[common_times]
                pivot_data[TARGET_VARIABLE] = target_aligned
        
        # Calculate correlations with target
        if TARGET_VARIABLE in pivot_data.columns:
            correlations = pivot_data.corr()[TARGET_VARIABLE].drop(TARGET_VARIABLE).sort_values(key=abs, ascending=False)
            
            print(f"📊 Top 10 Features Correlated with {TARGET_VARIABLE}:")
            for i, (feature, corr) in enumerate(correlations.head(10).items(), 1):
                print(f"   {i:2d}. {feature}: {corr:.3f}")
            
            # Create correlation heatmap
            plt.figure(figsize=(12, 10))
            
            # Select top correlated features for heatmap
            top_features = correlations.head(20).index.tolist() + [TARGET_VARIABLE]
            corr_matrix = pivot_data[top_features].corr()
            
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdYlBu_r', 
                       center=0, square=True, fmt='.2f', cbar_kws={"shrink": .8})
            plt.title(f'Feature Correlation Heatmap - Top 20 Features vs {TARGET_VARIABLE}')
            plt.tight_layout()
            plt.savefig(self.reports_dir / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            # Create scatter plots for top correlations
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            axes = axes.flatten()
            
            for i, (feature, corr) in enumerate(correlations.head(6).items()):
                if i < 6:
                    valid_data = pivot_data[[feature, TARGET_VARIABLE]].dropna()
                    if len(valid_data) > 0:
                        axes[i].scatter(valid_data[feature], valid_data[TARGET_VARIABLE], 
                                      alpha=0.5, s=1)
                        axes[i].set_xlabel(feature)
                        axes[i].set_ylabel(TARGET_VARIABLE)
                        axes[i].set_title(f'{feature} vs {TARGET_VARIABLE}\nCorrelation: {corr:.3f}')
                        axes[i].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.reports_dir / 'correlation_scatterplots.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            print(f"📈 Correlation visualizations saved to: {self.reports_dir}")
        else:
            print(f"⚠️  Target variable {TARGET_VARIABLE} not found in correlation data")

    def analyze_time_causality(self):
        """Demonstrate 3-hour lead rule and lag analysis"""
        print(f"\n⏰ 7. TIME-CAUSALITY PREPARATION AND LAG ANALYSIS")
        print("-" * 50)
        
        if self.target_data is None or self.target_data.empty:
            print("❌ No target data available for causality analysis")
            return
        
        # Calculate lag steps for 3-hour prediction
        # Assuming 10-minute intervals: 3 hours = 180 minutes = 18 steps
        lag_steps = 18
        lag_hours = (lag_steps * EXPECTED_SAMPLING_MINUTES) / 60
        
        print(f"🎯 3-Hour Prediction Constraint Analysis:")
        print(f"   Required lead time: 3 hours")
        print(f"   Sampling interval: {EXPECTED_SAMPLING_MINUTES} minutes")
        print(f"   Lag steps required: {lag_steps}")
        print(f"   Actual lag time: {lag_hours:.1f} hours")
        
        # Prepare target data for lag analysis
        target_ts = self.target_data.set_index('time')['data'].sort_index()
        
        # Create lagged version (shift forward to simulate prediction scenario)
        target_lagged = target_ts.shift(lag_steps)
        
        # Find overlapping period
        valid_period = target_ts.index.intersection(target_lagged.index)
        if len(valid_period) > 1000:  # Need sufficient data
            
            # Get a representative predictor feature
            if self.combined_data is not None and not self.combined_data.empty:
                # Select a highly correlated predictor if available
                sample_sensor = self.combined_data['sensor_id'].iloc[0]
                predictor_data = self.combined_data[self.combined_data['sensor_id'] == sample_sensor]
                predictor_ts = predictor_data.set_index('time')['data'].sort_index()
                
                # Align all time series
                common_times = target_ts.index.intersection(predictor_ts.index).intersection(valid_period)
                
                if len(common_times) > 100:
                    target_aligned = target_ts.loc[common_times]
                    target_lag_aligned = target_lagged.loc[common_times]
                    predictor_aligned = predictor_ts.loc[common_times]
                    
                    # Create causality visualization
                    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
                    
                    # Plot 1: Time series comparison (1 week sample)
                    week_sample = common_times[:1008]  # ~1 week at 10-min intervals
                    axes[0].plot(week_sample, target_aligned.loc[week_sample], 
                               label=f'{TARGET_VARIABLE} (Current)', linewidth=2, color='red')
                    axes[0].plot(week_sample, target_lag_aligned.loc[week_sample], 
                               label=f'{TARGET_VARIABLE} (3h ago)', linewidth=2, color='blue', alpha=0.7)
                    axes[0].set_title('3-Hour Time-Causality Demonstration (1 Week Sample)')
                    axes[0].set_ylabel('Target Value')
                    axes[0].legend()
                    axes[0].grid(True, alpha=0.3)
                    
                    # Plot 2: Predictor vs current target
                    axes[1].scatter(predictor_aligned.loc[week_sample], target_aligned.loc[week_sample], 
                                  alpha=0.6, s=10, color='green')
                    corr_current = predictor_aligned.corr(target_aligned)
                    axes[1].set_xlabel(f'{sample_sensor} (Predictor)')
                    axes[1].set_ylabel(f'{TARGET_VARIABLE} (Current)')
                    axes[1].set_title(f'Current Relationship (r={corr_current:.3f})')
                    axes[1].grid(True, alpha=0.3)
                    
                    # Plot 3: Predictor vs future target (3h prediction)
                    future_target = target_ts.shift(-lag_steps).loc[common_times]
                    axes[2].scatter(predictor_aligned.loc[week_sample], future_target.loc[week_sample], 
                                  alpha=0.6, s=10, color='orange')
                    corr_future = predictor_aligned.corr(future_target)
                    axes[2].set_xlabel(f'{sample_sensor} (Predictor)')
                    axes[2].set_ylabel(f'{TARGET_VARIABLE} (3h Future)')
                    axes[2].set_title(f'3-Hour Prediction Relationship (r={corr_future:.3f})')
                    axes[2].grid(True, alpha=0.3)
                    
                    plt.tight_layout()
                    plt.savefig(self.reports_dir / 'time_causality_analysis.png', dpi=300, bbox_inches='tight')
                    plt.show()
                    
                    print(f"📊 Causality Analysis Results:")
                    print(f"   Current correlation: {corr_current:.3f}")
                    print(f"   3-hour prediction correlation: {corr_future:.3f}")
                    print(f"   Predictive signal strength: {'Strong' if abs(corr_future) > 0.5 else 'Moderate' if abs(corr_future) > 0.3 else 'Weak'}")
                    
                    print(f"📈 Time-causality visualization saved to: {self.reports_dir / 'time_causality_analysis.png'}")
                else:
                    print("⚠️  Insufficient overlapping data for causality analysis")
            else:
                print("⚠️  No predictor data available for causality analysis")
        else:
            print("⚠️  Insufficient target data for lag analysis")

    def detect_outliers_and_drift(self):
        """Outlier detection and seasonal drift analysis"""
        print(f"\n📊 8. OUTLIER DETECTION AND DRIFT ANALYSIS")
        print("-" * 50)
        
        if self.target_data is None or self.target_data.empty:
            print("❌ No target data available for outlier analysis")
            return
        
        target_values = self.target_data['data'].dropna()
        
        # IQR-based outlier detection
        Q1 = target_values.quantile(0.25)
        Q3 = target_values.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_iqr = target_values[(target_values < lower_bound) | (target_values > upper_bound)]
        outlier_pct_iqr = (len(outliers_iqr) / len(target_values)) * 100
        
        # Z-score based outlier detection
        z_scores = np.abs(stats.zscore(target_values))
        outliers_zscore = target_values[z_scores > 3]
        outlier_pct_zscore = (len(outliers_zscore) / len(target_values)) * 100
        
        print(f"📊 Outlier Analysis for {TARGET_VARIABLE}:")
        print(f"   IQR method: {len(outliers_iqr):,} outliers ({outlier_pct_iqr:.2f}%)")
        print(f"   Z-score method (>3σ): {len(outliers_zscore):,} outliers ({outlier_pct_zscore:.2f}%)")
        print(f"   IQR bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
        
        # Monthly drift analysis
        self.target_data['month'] = self.target_data['time'].dt.month
        monthly_stats = self.target_data.groupby('month')['data'].agg(['mean', 'median', 'std', 'count'])
        
        print(f"\n📅 Monthly Drift Analysis:")
        for month, stats_row in monthly_stats.iterrows():
            print(f"   Month {month:2d}: Mean={stats_row['mean']:6.2f}, "
                  f"Median={stats_row['median']:6.2f}, Std={stats_row['std']:5.2f}, "
                  f"Count={stats_row['count']:,}")
        
        # Create visualizations
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Box plot for outlier visualization
        axes[0, 0].boxplot(target_values, vert=True)
        axes[0, 0].set_title(f'{TARGET_VARIABLE} - Box Plot (Outlier Detection)')
        axes[0, 0].set_ylabel('Temperature (°C)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Time series with outliers highlighted
        axes[0, 1].plot(self.target_data['time'], self.target_data['data'], 
                       linewidth=0.5, alpha=0.7, color='blue', label='Normal')
        outlier_mask = (self.target_data['data'] < lower_bound) | (self.target_data['data'] > upper_bound)
        if outlier_mask.any():
            axes[0, 1].scatter(self.target_data.loc[outlier_mask, 'time'], 
                              self.target_data.loc[outlier_mask, 'data'], 
                              color='red', s=10, alpha=0.7, label='Outliers (IQR)')
        axes[0, 1].axhline(y=lower_bound, color='red', linestyle='--', alpha=0.5)
        axes[0, 1].axhline(y=upper_bound, color='red', linestyle='--', alpha=0.5)
        axes[0, 1].set_title(f'{TARGET_VARIABLE} - Time Series with Outliers')
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Temperature (°C)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Monthly boxplot for drift analysis
        monthly_data = [self.target_data[self.target_data['month'] == month]['data'].values 
                       for month in sorted(self.target_data['month'].unique())]
        axes[1, 0].boxplot(monthly_data, labels=sorted(self.target_data['month'].unique()))
        axes[1, 0].set_title(f'{TARGET_VARIABLE} - Monthly Distribution')
        axes[1, 0].set_xlabel('Month')
        axes[1, 0].set_ylabel('Temperature (°C)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Monthly means trend
        axes[1, 1].plot(monthly_stats.index, monthly_stats['mean'], marker='o', 
                       linewidth=2, markersize=8, color='green')
        axes[1, 1].fill_between(monthly_stats.index, 
                               monthly_stats['mean'] - monthly_stats['std'],
                               monthly_stats['mean'] + monthly_stats['std'],
                               alpha=0.3, color='green')
        axes[1, 1].set_title(f'{TARGET_VARIABLE} - Monthly Mean Trend')
        axes[1, 1].set_xlabel('Month')
        axes[1, 1].set_ylabel('Temperature (°C)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.reports_dir / 'outlier_drift_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📈 Outlier and drift analysis saved to: {self.reports_dir / 'outlier_drift_analysis.png'}")
        
        # Store results
        self.analysis_results['outlier_analysis'] = {
            'iqr_outliers': len(outliers_iqr),
            'iqr_percentage': outlier_pct_iqr,
            'zscore_outliers': len(outliers_zscore),
            'zscore_percentage': outlier_pct_zscore,
            'monthly_stats': monthly_stats.to_dict()
        }

    def analyze_missing_data_patterns(self):
        """Analyze missing data patterns and recommend imputation strategies"""
        print(f"\n📋 9. MISSING DATA ANALYSIS AND IMPUTATION STRATEGY")
        print("-" * 50)
        
        missing_analysis = {}
        
        # Analyze target variable missing data
        if self.target_data is not None and not self.target_data.empty:
            target_missing = self.target_data['data'].isnull().sum()
            target_total = len(self.target_data)
            target_missing_pct = (target_missing / target_total) * 100
            
            print(f"🎯 Target Variable Missing Data:")
            print(f"   Missing records: {target_missing:,}/{target_total:,} ({target_missing_pct:.2f}%)")
            
            missing_analysis['target'] = {
                'missing_count': target_missing,
                'total_count': target_total,
                'missing_percentage': target_missing_pct
            }
        
        # Analyze sample sensor data missing patterns
        if self.combined_data is not None and not self.combined_data.empty:
            sensor_missing = {}
            
            for sensor in self.combined_data['sensor_id'].unique():
                sensor_data = self.combined_data[self.combined_data['sensor_id'] == sensor]
                missing_count = sensor_data['data'].isnull().sum()
                total_count = len(sensor_data)
                missing_pct = (missing_count / total_count) * 100
                
                sensor_missing[sensor] = {
                    'missing_count': missing_count,
                    'total_count': total_count,
                    'missing_percentage': missing_pct
                }
            
            # Summarize missing data patterns
            missing_percentages = [info['missing_percentage'] for info in sensor_missing.values()]
            
            print(f"\n📊 Sample Sensors Missing Data Summary:")
            print(f"   Sensors analyzed: {len(sensor_missing)}")
            print(f"   Average missing: {np.mean(missing_percentages):.2f}%")
            print(f"   Max missing: {np.max(missing_percentages):.2f}%")
            print(f"   Sensors with >10% missing: {sum(1 for pct in missing_percentages if pct > 10)}")
            print(f"   Sensors with >50% missing: {sum(1 for pct in missing_percentages if pct > 50)}")
            
            missing_analysis['sensors'] = sensor_missing
            missing_analysis['summary'] = {
                'average_missing': np.mean(missing_percentages),
                'max_missing': np.max(missing_percentages),
                'high_missing_sensors': sum(1 for pct in missing_percentages if pct > 10)
            }
            
            # Create missing data visualization
            plt.figure(figsize=(12, 8))
            
            # Missing data heatmap for top sensors
            top_sensors = sorted(sensor_missing.keys())[:20]  # Show first 20 sensors
            
            # Create a simple missing data summary bar chart instead of heatmap
            sensor_names = []
            missing_percentages = []
            
            for sensor in top_sensors:
                sensor_names.append(sensor[:15] + '...' if len(sensor) > 15 else sensor)  # Truncate names
                missing_percentages.append(sensor_missing[sensor]['missing_percentage'])
            
            if sensor_names:
                plt.figure(figsize=(14, 8))
                bars = plt.bar(range(len(sensor_names)), missing_percentages, 
                              color=['red' if pct > 10 else 'orange' if pct > 5 else 'green' for pct in missing_percentages])
                plt.xlabel('Sensors')
                plt.ylabel('Missing Data Percentage (%)')
                plt.title('Missing Data Percentage by Sensor')
                plt.xticks(range(len(sensor_names)), sensor_names, rotation=45, ha='right')
                plt.grid(True, alpha=0.3)
                
                # Add percentage labels on bars
                for i, (bar, pct) in enumerate(zip(bars, missing_percentages)):
                    if pct > 0:
                        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                                f'{pct:.1f}%', ha='center', va='bottom', fontsize=8)
                
                plt.tight_layout()
                plt.savefig(self.reports_dir / 'missing_data_heatmap.png', dpi=300, bbox_inches='tight')
                plt.show()
        
        # Recommend imputation strategies
        print(f"\n💡 IMPUTATION STRATEGY RECOMMENDATIONS:")
        
        if missing_analysis.get('target', {}).get('missing_percentage', 0) < 5:
            print("✅ Target Variable:")
            print("   - Low missing rate (<5%) - use forward fill or linear interpolation")
            print("   - Consider time-based interpolation to maintain temporal patterns")
        elif missing_analysis.get('target', {}).get('missing_percentage', 0) < 20:
            print("⚠️  Target Variable:")
            print("   - Moderate missing rate (5-20%) - use advanced interpolation")
            print("   - Consider seasonal decomposition + interpolation")
            print("   - Evaluate impact on model performance")
        else:
            print("🚨 Target Variable:")
            print("   - High missing rate (>20%) - investigate data collection issues")
            print("   - Consider excluding periods with excessive missing data")
        
        avg_sensor_missing = missing_analysis.get('summary', {}).get('average_missing', 0)
        if avg_sensor_missing < 10:
            print("✅ Sensor Features:")
            print("   - Low average missing rate - use forward fill or mean imputation")
            print("   - Group similar sensors for cross-imputation")
        elif avg_sensor_missing < 30:
            print("⚠️  Sensor Features:")
            print("   - Moderate missing rate - use advanced imputation methods")
            print("   - Consider KNN imputation or matrix factorization")
            print("   - Validate imputation quality before training")
        else:
            print("🚨 Sensor Features:")
            print("   - High missing rate - significant data quality issues")
            print("   - Consider feature selection based on completeness")
            print("   - Investigate systematic data collection problems")
        
        self.analysis_results['missing_data'] = missing_analysis
        
        print(f"📈 Missing data visualization saved to: {self.reports_dir / 'missing_data_heatmap.png'}")

    def compare_historical_data(self):
        """Optional: Compare 2024 vs 2025 data patterns"""
        print(f"\n📅 10. HISTORICAL DATA COMPARISON (2024 vs 2025)")
        print("-" * 50)
        
        # Check if historical data exists
        historical_target_data = []
        
        for month in HISTORICAL_MONTHS:
            # Check both historical directories
            for year_dir in ["12590466", "14591934"]:
                month_dir = self.data_dir.parent / year_dir / f"RBHU-2024-{month}"
                if month_dir.exists():
                    target_files = list(month_dir.glob(f"**/*{TARGET_VARIABLE}*.parquet"))
                    if target_files:
                        try:
                            df = pd.read_parquet(target_files[0])
                            df['time'] = pd.to_datetime(df['time'])
                            df['year'] = 2024
                            df['month'] = int(month)
                            historical_target_data.append(df)
                            break  # Found data for this month
                        except Exception as e:
                            continue
        
        if historical_target_data and self.target_data is not None:
            # Combine historical data
            historical_df = pd.concat(historical_target_data, ignore_index=True)
            print(f"📊 Historical data loaded: {len(historical_df):,} records from 2024")
            
            # Add year column to 2025 data
            current_df = self.target_data.copy()
            current_df['year'] = 2025
            
            # Compare monthly means
            historical_monthly = historical_df.groupby('month')['data'].mean()
            current_monthly = current_df.groupby('month')['data'].mean()
            
            # Create comparison visualization
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # Monthly comparison
            months_2024 = historical_monthly.index
            months_2025 = current_monthly.index
            common_months = set(months_2024).intersection(set(months_2025))
            
            if common_months:
                common_months = sorted(common_months)
                values_2024 = [historical_monthly[m] for m in common_months]
                values_2025 = [current_monthly[m] for m in common_months]
                
                axes[0, 0].plot(common_months, values_2024, marker='o', linewidth=2, 
                               label='2024', color='blue')
                axes[0, 0].plot(common_months, values_2025, marker='s', linewidth=2, 
                               label='2025', color='red')
                axes[0, 0].set_title(f'{TARGET_VARIABLE} - Monthly Means Comparison')
                axes[0, 0].set_xlabel('Month')
                axes[0, 0].set_ylabel('Temperature (°C)')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)
                
                # Year-over-year difference
                differences = [values_2025[i] - values_2024[i] for i in range(len(common_months))]
                axes[0, 1].bar(common_months, differences, color=['green' if d > 0 else 'red' for d in differences])
                axes[0, 1].set_title(f'{TARGET_VARIABLE} - Year-over-Year Difference (2025 - 2024)')
                axes[0, 1].set_xlabel('Month')
                axes[0, 1].set_ylabel('Temperature Difference (°C)')
                axes[0, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
                axes[0, 1].grid(True, alpha=0.3)
                
                print(f"📊 Year-over-Year Comparison:")
                for month, diff in zip(common_months, differences):
                    direction = "↑" if diff > 0 else "↓" if diff < 0 else "→"
                    print(f"   Month {month:2d}: {diff:+6.2f}°C {direction}")
            
            # Distribution comparison
            axes[1, 0].hist(historical_df['data'].dropna(), bins=50, alpha=0.7, 
                           label='2024', color='blue', density=True)
            axes[1, 0].hist(current_df['data'].dropna(), bins=50, alpha=0.7, 
                           label='2025', color='red', density=True)
            axes[1, 0].set_title(f'{TARGET_VARIABLE} - Distribution Comparison')
            axes[1, 0].set_xlabel('Temperature (°C)')
            axes[1, 0].set_ylabel('Density')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # Statistical comparison
            stats_2024 = {
                'mean': historical_df['data'].mean(),
                'std': historical_df['data'].std(),
                'min': historical_df['data'].min(),
                'max': historical_df['data'].max()
            }
            
            stats_2025 = {
                'mean': current_df['data'].mean(),
                'std': current_df['data'].std(),
                'min': current_df['data'].min(),
                'max': current_df['data'].max()
            }
            
            # Box plot comparison
            axes[1, 1].boxplot([historical_df['data'].dropna(), current_df['data'].dropna()], 
                              labels=['2024', '2025'])
            axes[1, 1].set_title(f'{TARGET_VARIABLE} - Statistical Comparison')
            axes[1, 1].set_ylabel('Temperature (°C)')
            axes[1, 1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.reports_dir / 'historical_comparison.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            print(f"\n📊 Statistical Summary:")
            print(f"   2024: Mean={stats_2024['mean']:.2f}°C, Std={stats_2024['std']:.2f}°C")
            print(f"   2025: Mean={stats_2025['mean']:.2f}°C, Std={stats_2025['std']:.2f}°C")
            print(f"   Change: {stats_2025['mean'] - stats_2024['mean']:+.2f}°C mean, "
                  f"{stats_2025['std'] - stats_2024['std']:+.2f}°C std")
            
            print(f"📈 Historical comparison saved to: {self.reports_dir / 'historical_comparison.png'}")
            
        else:
            print("ℹ️  No historical data available for comparison")

    def complete_remaining_analyses(self):
        """Complete any remaining analyses that may have been skipped"""
        print(f"\n🔄 COMPLETING REMAINING ANALYSES")
        print("-" * 50)
        
        # Complete outlier analysis if not done
        if 'outlier_analysis' not in self.analysis_results:
            try:
                self.detect_outliers_and_drift()
            except Exception as e:
                print(f"⚠️  Outlier analysis skipped: {e}")
        
        # Complete missing data analysis if not done
        try:
            self.analyze_missing_data_patterns()
        except Exception as e:
            print(f"⚠️  Missing data analysis completed with modifications: {e}")
        
        # Complete historical comparison
        try:
            self.compare_historical_data()
        except Exception as e:
            print(f"ℹ️  Historical comparison skipped: {e}")
    
    def generate_summary_report(self):
        """Generate comprehensive summary report"""
        print(f"\n📋 11. COMPREHENSIVE SUMMARY REPORT")
        print("=" * 70)
        
        # Compile all analysis results
        summary_report = {
            'analysis_timestamp': datetime.now().isoformat(),
            'dataset_info': {
                'target_variable': TARGET_VARIABLE,
                'training_period': '2025-01 to 2025-05',
                'expected_sampling_minutes': EXPECTED_SAMPLING_MINUTES
            },
            'data_quality_assessment': {},
            'recommendations': [],
            'model_readiness_score': 0
        }
        
        # Calculate data quality score
        quality_score = 100
        critical_issues = []
        recommendations = []
        
        # Check data availability
        if self.target_data is not None and not self.target_data.empty:
            target_records = len(self.target_data)
            summary_report['dataset_info']['target_records'] = target_records
            print(f"✅ Target Variable Data: {target_records:,} records loaded")
        else:
            quality_score -= 50
            critical_issues.append("Target variable data not available")
            print(f"❌ Target Variable Data: Not available")
        
        # Check data integrity
        if 'data_integrity' in self.analysis_results:
            integrity = self.analysis_results['data_integrity']
            
            # Target variable integrity
            if 'target_variable' in integrity:
                target_integrity = integrity['target_variable']
                dup_pct = (target_integrity.get('duplicate_timestamps', 0) / 
                          target_integrity.get('total_records', 1)) * 100
                
                if dup_pct > 5:
                    quality_score -= 10
                    recommendations.append(f"Address duplicate timestamps ({dup_pct:.1f}%)")
                
                freq_consistent = target_integrity.get('sampling_frequency', {}).get('frequency_consistent', True)
                if not freq_consistent:
                    quality_score -= 10
                    recommendations.append("Investigate sampling frequency inconsistencies")
        
        # Check missing data
        if 'missing_data' in self.analysis_results:
            missing_data = self.analysis_results['missing_data']
            
            target_missing_pct = missing_data.get('target', {}).get('missing_percentage', 0)
            if target_missing_pct > 20:
                quality_score -= 20
                critical_issues.append(f"High target missing rate ({target_missing_pct:.1f}%)")
            elif target_missing_pct > 5:
                quality_score -= 10
                recommendations.append(f"Address target missing data ({target_missing_pct:.1f}%)")
            
            avg_sensor_missing = missing_data.get('summary', {}).get('average_missing', 0)
            if avg_sensor_missing > 30:
                quality_score -= 15
                critical_issues.append(f"High sensor missing rate ({avg_sensor_missing:.1f}%)")
            elif avg_sensor_missing > 10:
                quality_score -= 5
                recommendations.append(f"Implement sensor imputation strategy")
        
        # Check outliers
        if 'outlier_analysis' in self.analysis_results:
            outlier_data = self.analysis_results['outlier_analysis']
            outlier_pct = outlier_data.get('iqr_percentage', 0)
            
            if outlier_pct > 10:
                quality_score -= 10
                recommendations.append(f"Investigate high outlier rate ({outlier_pct:.1f}%)")
            elif outlier_pct > 5:
                quality_score -= 5
                recommendations.append("Consider outlier handling strategy")
        
        quality_score = max(0, quality_score)  # Ensure non-negative
        
        # Determine model readiness
        if quality_score >= 80:
            readiness_status = "✅ READY FOR MODEL TRAINING"
            readiness_color = "green"
        elif quality_score >= 60:
            readiness_status = "⚠️  READY WITH PRECAUTIONS"
            readiness_color = "orange"
        else:
            readiness_status = "❌ NOT READY - CRITICAL ISSUES"
            readiness_color = "red"
        
        # Add general recommendations
        recommendations.extend([
            "Implement data validation pipeline",
            "Set up temporal consistency checks",
            "Create feature engineering workflow",
            "Establish model evaluation framework",
            "Monitor data quality in production"
        ])
        
        summary_report['data_quality_assessment'] = {
            'quality_score': quality_score,
            'readiness_status': readiness_status,
            'critical_issues': critical_issues
        }
        summary_report['recommendations'] = recommendations
        summary_report['model_readiness_score'] = quality_score
        
        # Print summary
        print(f"\n🎯 DATA QUALITY ASSESSMENT")
        print(f"Quality Score: {quality_score}/100")
        print(f"Model Readiness: {readiness_status}")
        
        if critical_issues:
            print(f"\n🚨 CRITICAL ISSUES:")
            for issue in critical_issues:
                print(f"   • {issue}")
        
        print(f"\n💡 RECOMMENDATIONS:")
        for rec in recommendations[:8]:  # Show top 8 recommendations
            print(f"   • {rec}")
        
        # Dataset summary
        print(f"\n📊 DATASET SUMMARY:")
        if self.target_data is not None:
            print(f"   Target records: {len(self.target_data):,}")
            print(f"   Date range: {self.target_data['time'].min()} to {self.target_data['time'].max()}")
            print(f"   Duration: {(self.target_data['time'].max() - self.target_data['time'].min()).days} days")
        
        if self.combined_data is not None:
            print(f"   Sample sensor records: {len(self.combined_data):,}")
            print(f"   Unique sensors: {self.combined_data['sensor_id'].nunique()}")
            print(f"   Buildings: {sorted(self.combined_data['building'].unique())}")
        
        print(f"   Files discovered: {sum(len(files) for files in self.file_inventory.values()):,}")
        
        # Save detailed report
        report_path = self.output_dir / 'eda_summary_report.json'
        with open(report_path, 'w') as f:
            json.dump(summary_report, f, indent=2, default=str)
        
        print(f"\n💾 Detailed report saved to: {report_path}")
        print(f"📈 All visualizations saved to: {self.reports_dir}")
        
        print(f"\n" + "="*70)
        print(f"🎯 EDA ANALYSIS COMPLETE - {readiness_status}")
        print(f"="*70)
        
        return summary_report

def main():
    """Main execution function"""
    print("Starting Comprehensive EDA for ELIAS AI Building Load Prediction...")
    
    try:
        # Initialize EDA analyzer
        analyzer = BuildingDataEDA()
        
        # Execute comprehensive analysis
        print("\n🔄 Executing Comprehensive EDA Pipeline...")
        
        # 1. Discover files
        file_inventory = analyzer.discover_files()
        
        # 2. Load target variable data
        target_data = analyzer.load_target_variable_data()
        
        # 3. Load sample sensor data
        sample_data = analyzer.load_sample_sensor_data(sample_size=100)
        
        # 4. Run data integrity checks
        analyzer.run_data_integrity_checks()
        
        # 5. Target variable analysis
        analyzer.create_target_variable_analysis()
        
        # 6. Feature correlation analysis
        analyzer.create_feature_correlation_analysis()
        
        # 7. Time causality analysis
        analyzer.analyze_time_causality()
        
        # 8. Outlier and drift analysis
        analyzer.detect_outliers_and_drift()
        
        # 9. Missing data analysis
        analyzer.analyze_missing_data_patterns()
        
        # 10. Complete remaining analyses
        analyzer.complete_remaining_analyses()
        
        # 11. Generate summary report
        final_report = analyzer.generate_summary_report()
        
        print("\n✅ Comprehensive EDA completed successfully!")
        return final_report
        
    except Exception as e:
        print(f"\n❌ EDA failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()